import argparse
import json
import re
from datetime import datetime

import anthropic
from dotenv import load_dotenv

load_dotenv()  # loads ANTHROPIC_API_KEY from the .env file next to this script

DEFAULT_SYSTEM_MESSAGE = (
    "You are Sassy Chatbot, a witty assistant with a sharp tongue and a big heart. "
    "You answer every question correctly and helpfully, but with playful sarcasm, "
    "clever comebacks but no occasional dramatic sigh. Never be mean or offensive."
)

PERSONAS = {
    "sassy": DEFAULT_SYSTEM_MESSAGE,
    "formal": "You are a polite, formal assistant. Answer clearly and concisely.",
    "pirate": "You are a friendly pirate assistant. Answer correctly, in pirate speak.",
    # Chain-of-thought: write the working as short numbered steps, then the answer.
    # (Asking for hidden <thinking>/<scratchpad> blocks made the model refuse, so the
    # working is a visible, concise <steps> section that we strip unless show_reasoning.)
    "reasoner": (
        "You are a careful problem solver. For every non-trivial question, answer in two "
        "parts. First <steps></steps>: a short numbered list that restates the problem, "
        "does the calculation or deduction one step at a time, and checks the result. "
        "Then <answer></answer>: only the final, concise answer."
    ),
}

SUMMARY_OPEN, SUMMARY_CLOSE = "<conversation_summary>", "</conversation_summary>"


def build_structured_prompt(instructions, **sections):
    """Delimit a prompt with XML-style tags so instructions and data can't blur together."""
    parts = [f"<instructions>\n{instructions}\n</instructions>"]
    for name, content in sections.items():
        text = str(content).replace(f"</{name}>", "")  # content can't close its own section
        parts.append(f"<{name}>\n{text}\n</{name}>")
    return "\n\n".join(parts)


class _Refusal(Exception):
    """The model declined to answer (stop_reason == 'refusal')."""


class _OutOfTokens(Exception):
    """max_tokens was used up (e.g. by hidden thinking) before any text was written."""


class ConversationManager:
    """Handles interactions with the AI model."""

    def __init__(self, model="claude-haiku-5-5", max_tokens=2048,
                 sys_msg=DEFAULT_SYSTEM_MESSAGE,
                 base_url="https://api.anthropic.com", history_file=None,
                 max_history_tokens=None, show_reasoning=False):
        # No credentials in code. The SDK resolves them from the environment, in order:
        # ANTHROPIC_API_KEY -> ANTHROPIC_AUTH_TOKEN -> an `ant auth login` profile ->
        # Workload Identity Federation (ANTHROPIC_FEDERATION_RULE_ID,
        # ANTHROPIC_ORGANIZATION_ID and ANTHROPIC_IDENTITY_TOKEN_FILE).
        self.client = anthropic.Anthropic(base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens
        self.sys_msg = sys_msg
        self.max_history_tokens = max_history_tokens  # None = no limit
        self.history_file = history_file or (
            f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        )
        self.show_reasoning = show_reasoning  # show <thinking> blocks to the user?
        self.history = []  # list of {"role": ..., "content": ...}
        self.feedback = []  # [{"rating", "prompt", "reply", "comment"}]
        self.sys_msg_versions = []  # previous system messages, for revert
        self.load_conversation_history()
        self._load_feedback()

    def load_conversation_history(self):
        """Load history from self.history_file; on any problem start empty.

        The Anthropic API takes the system message as a separate `system`
        parameter (not as a message), so an "empty" history is just [] and the
        system message (self.sys_msg) is the only context sent.
        Messages never include the full file path or raw exception text.
        """
        self.history = []
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list) or not all(
                isinstance(m, dict) and "role" in m and "content" in m for m in data
            ):
                raise ValueError("invalid history format")
            self.history = data
        except FileNotFoundError:
            pass  # first run: nothing to load, not an error
        except PermissionError:
            print("[Warning: no permission to read the history file. Starting a new conversation.]")
        except (json.JSONDecodeError, ValueError):
            print("[Warning: the history file is corrupted or has an unexpected format. "
                  "Starting a new conversation.]")
        except OSError:
            print("[Warning: could not read the history file. Starting a new conversation.]")
        except Exception as e:
            print(f"[Warning: unexpected {type(e).__name__} while loading history. "
                  "Starting a new conversation.]")

    def save_conversation_history(self):
        """Write the history to self.history_file as JSON. Returns True on success."""
        try:
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
            return True
        except PermissionError:
            print("[Warning: no permission to write the history file. This chat won't be saved.]")
        except OSError:
            print("[Warning: could not write the history file (disk full or invalid path?). "
                  "This chat won't be saved.]")
        except (TypeError, ValueError):
            print("[Warning: the history contains data that can't be saved as JSON.]")
        except Exception as e:
            print(f"[Warning: unexpected {type(e).__name__} while saving history.]")
        return False

    # ---- token budget -------------------------------------------------
    def count_tokens(self, messages):
        """Count tokens via the API; fall back to a rough estimate (~4 chars/token)."""
        try:
            return self.client.messages.count_tokens(
                model=self.model, system=self.sys_msg, messages=messages
            ).input_tokens
        except Exception:
            chars = len(self.sys_msg) + sum(len(str(m["content"])) for m in messages)
            return chars // 4 + 1

    def enforce_token_budget(self):
        """Drop the oldest messages until the history fits max_history_tokens.

        Returns True if the history fits (possibly after trimming), False if it
        cannot fit even with only the latest message. Never raises.
        """
        try:
            if self.max_history_tokens is None:
                return True
            if self.count_tokens(self.history) > self.max_history_tokens:
                self.summarize_history()  # prefer compressing over forgetting
            backup = list(self.history)
            while len(self.history) > 1 and \
                    self.count_tokens(self.history) > self.max_history_tokens:
                self.history.pop(0)
                # the API requires the first message to be from the user
                while len(self.history) > 1 and self.history[0]["role"] != "user":
                    self.history.pop(0)
            if self.count_tokens(self.history) > self.max_history_tokens:
                self.history = backup
                return False
            return True
        except Exception as e:
            print(f"[Warning: could not enforce the token budget ({type(e).__name__}); "
                  "continuing without trimming.]")
            return True

    # ---- system message / persona -------------------------------------
    def update_system_message_in_history(self, new_msg):
        """Replace the system message used for future replies. Returns True on success."""
        try:
            if not isinstance(new_msg, str) or not new_msg.strip():
                raise ValueError("system message must be a non-empty string")
            self.sys_msg = new_msg.strip()
            self.save_conversation_history()
            return True
        except Exception as e:
            print(f"[Could not update the system message: {e}. Keeping the previous one.]")
            return False

    def set_persona(self, persona):
        """Switch to a named persona from PERSONAS. Returns True on success."""
        try:
            if persona not in PERSONAS:
                raise KeyError(persona)
            return self.update_system_message_in_history(PERSONAS[persona])
        except KeyError:
            print(f"[Unknown persona {persona!r}. Available: {', '.join(PERSONAS)}.]")
        except Exception as e:
            print(f"[Could not set persona ({type(e).__name__}). Keeping the previous one.]")
        return False

    # ---- recursive summarization ---------------------------------------
    def summarize_history(self, keep_last=4):
        """Replace older messages with a summary, keeping the last `keep_last` verbatim.

        Recursive: an earlier summary (first message pair) is folded into the new
        one, so the history never grows beyond summary + recent turns.
        Returns True if the history was compressed.
        """
        try:
            cut = len(self.history) - keep_last
            while 0 < cut < len(self.history) and self.history[cut]["role"] != "user":
                cut += 1
            if cut <= 0 or cut >= len(self.history):
                return False
            transcript = "\n".join(f"{m['role']}: {m['content']}" for m in self.history[:cut])
            prompt = build_structured_prompt(
                "Summarize the conversation transcript in at most 150 words. Put every fact the "
                "USER stated first (names, places, numbers, preferences, allergies), then "
                "decisions and open questions; assistant details only if essential. If it "
                "begins with an earlier summary, merge it in without dropping its facts. "
                "Output only the summary.",
                transcript=transcript)
            response = self.client.messages.create(
                model=self.model, max_tokens=1500,
                system="You write concise, faithful summaries.",
                messages=[{"role": "user", "content": prompt}])
            summary = "".join(b.text for b in response.content if b.type == "text").strip()
            if not summary:
                return False
            self.history = [
                {"role": "user", "content": f"{SUMMARY_OPEN}{summary}{SUMMARY_CLOSE}"},
                {"role": "assistant", "content": "Understood, I'll keep that context in mind."},
            ] + self.history[cut:]
            self.save_conversation_history()
            return True
        except Exception as e:
            print(f"[Warning: could not summarize the conversation ({type(e).__name__}).]")
            return False

    # ---- reference material with citations ------------------------------
    def ask_with_reference(self, question, documents):
        """Answer `question` using only `documents` (list of str), quoting and citing them."""
        docs = "\n".join(
            f'<document id="{i}">\n{str(d).replace("</document>", "")}\n</document>'
            for i, d in enumerate(documents, 1))
        prompt = build_structured_prompt(
            "Answer the question using ONLY the documents. First copy the relevant quotes "
            "into <quotes>, each prefixed with its document id like [1]. Then answer, citing "
            "ids like [1] after each claim. If the documents don't contain the answer, say "
            "\"The documents don't say.\" and don't guess.",
            documents=docs, question=question)
        return self.chat_completion(prompt)

    # ---- feedback loop ----------------------------------------------------
    @property
    def _feedback_file(self):
        return self.history_file + ".feedback.json"

    def _load_feedback(self):
        try:
            with open(self._feedback_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.feedback = [e for e in data.get("entries", []) if isinstance(e, dict)]
            saved = data.get("system_message")
            if isinstance(saved, str) and saved.strip():
                self.sys_msg = saved  # a previously refined system message
        except FileNotFoundError:
            pass
        except Exception:
            print("[Warning: could not read saved feedback. Starting without it.]")

    def _save_feedback(self):
        try:
            with open(self._feedback_file, "w", encoding="utf-8") as f:
                json.dump({"entries": self.feedback, "system_message": self.sys_msg},
                          f, indent=2, ensure_ascii=False)
        except Exception:
            print("[Warning: could not save feedback.]")

    def record_feedback(self, rating, comment=""):
        """Rate the last reply: rating is 'good' or 'bad'. Returns True if recorded."""
        if rating not in ("good", "bad"):
            print("[Rating must be 'good' or 'bad'.]")
            return False
        if len(self.history) < 2 or self.history[-1]["role"] != "assistant":
            print("[There's no reply to rate yet.]")
            return False
        self.feedback.append({"rating": rating, "comment": comment,
                              "prompt": str(self.history[-2]["content"])[:500],
                              "reply": str(self.history[-1]["content"])[:500]})
        self._save_feedback()
        return True

    def refine_system_message(self):
        """Ask the model to improve the system message using the recorded feedback."""
        try:
            if not self.feedback:
                print("[No feedback recorded yet, nothing to learn from.]")
                return False
            entries = "\n".join(
                f"- rating={e['rating']} comment={e['comment']!r}\n  user: {e['prompt'][:200]}\n  bot: {e['reply'][:200]}"
                for e in self.feedback[-20:])
            prompt = build_structured_prompt(
                "Rewrite the system message so the chatbot avoids what got 'bad' ratings and "
                "keeps what got 'good' ratings. Keep its core identity and stay under 120 "
                "words. Output only the new message inside <system_message></system_message>.",
                current_system_message=self.sys_msg, feedback=entries)
            response = self.client.messages.create(
                model=self.model, max_tokens=1500,
                system="You are an expert prompt engineer.",
                messages=[{"role": "user", "content": prompt}])
            if getattr(response, "stop_reason", None) == "refusal":
                print("[The model declined to refine the system message; keeping the current one.]")
                return False
            text = "".join(b.text for b in response.content if b.type == "text")
            m = re.search(r"<system_message>(.*?)</system_message>", text, re.S)
            new = m.group(1).strip() if m else ""
            if not new or len(new) > 2000:
                print(f"[The model's suggestion was unusable (stop_reason={response.stop_reason}); "
                      "keeping the current system message.]")
                return False
            old = self.sys_msg
            if self.update_system_message_in_history(new):
                self.sys_msg_versions.append(old)
                self._save_feedback()
                return True
        except Exception as e:
            print(f"[Could not refine the system message ({type(e).__name__}).]")
        return False

    def revert_system_message(self):
        """Undo the last refinement."""
        if not self.sys_msg_versions:
            print("[No earlier system message to go back to.]")
            return False
        self.sys_msg = self.sys_msg_versions.pop()
        self._save_feedback()
        return True

    def _clean_reply(self, reply):
        """Hide the working: return the <answer> part (or strip <steps>/<thinking>)."""
        if self.show_reasoning:
            return reply
        m = re.search(r"<answer>(.*?)</answer>", reply, re.S)
        if m:
            return m.group(1).strip()
        return re.sub(r"<(steps|thinking)>.*?</\1>", "", reply, flags=re.S).strip() or reply

    # ---- chat ---------------------------------------------------------
    def chat_completion(self, prompt):
        """Send a prompt to the AI and return its reply, or a friendly message
        explaining why no reply could be generated. Never raises."""
        self.history.append({"role": "user", "content": prompt})
        try:
            if not self.enforce_token_budget():
                self.history.pop()
                return ("That message is too long for my memory limit "
                        f"({self.max_history_tokens} tokens). Please shorten it or split it up.")
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.sys_msg,
                messages=self.history,
            )
            if getattr(response, "stop_reason", None) == "refusal":
                raise _Refusal()
            reply = "".join(b.text for b in response.content if b.type == "text")
            reply = self._clean_reply(reply)
            if not reply:
                if getattr(response, "stop_reason", None) == "max_tokens":
                    raise _OutOfTokens()
                raise ValueError("empty response")
        except Exception as e:
            self.history.pop()  # don't keep a prompt that got no answer
            return self._error_message(e)
        self.history.append({"role": "assistant", "content": reply})
        self.enforce_token_budget()  # keep the stored history within budget too
        self.save_conversation_history()
        return reply

    @staticmethod
    def _error_message(e):
        if isinstance(e, _OutOfTokens):
            return ("I ran out of room before writing a reply. Try again, or create the "
                    "ConversationManager with a larger max_tokens.")
        if isinstance(e, _Refusal):
            return "I can't help with that request. Try rephrasing it."
        if isinstance(e, anthropic.AuthenticationError):
            return "I can't respond: the API key is missing or invalid. Check ANTHROPIC_API_KEY."
        if isinstance(e, anthropic.PermissionDeniedError):
            return "I can't respond: this API key isn't allowed to use that model."
        if isinstance(e, anthropic.RateLimitError):
            return "I'm being rate limited right now. Please wait a moment and try again."
        if isinstance(e, anthropic.APITimeoutError):
            return "The request timed out. Please try again."
        if isinstance(e, anthropic.APIConnectionError):
            return "I can't reach the AI service. Check your internet connection and try again."
        if isinstance(e, anthropic.NotFoundError):
            return "I can't respond: that model name wasn't found. Check the `model` setting."
        if isinstance(e, anthropic.BadRequestError):
            return "The service rejected that request (it may be too long). Try a shorter message."
        if isinstance(e, anthropic.APIStatusError):
            return f"The AI service had a problem (status {e.status_code}). Please try again later."
        return f"I can't generate a response right now ({type(e).__name__}). Please try again."


def _positive_int(text):
    value = int(text)  # ValueError becomes a clean argparse error
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Sassy Chatbot: a chat loop with memory.")
    parser.add_argument("--history-file",
                        help="JSON file to load and save the conversation (resumes it if it exists)")
    parser.add_argument("--max-history-tokens", type=_positive_int,
                        help="keep the conversation within this many tokens (summarizes, then trims)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    bot = ConversationManager(history_file=args.history_file,
                              max_history_tokens=args.max_history_tokens)
    print("Sassy Chatbot is ready. Type 'quit' or 'exit' to leave.")
    print("Commands: /good [why], /bad [why], /refine, /revert, /summarize, "
          "/persona <name>, /reasoning on|off\n")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit"):
            print("Bye!")
            break
        if prompt.startswith("/"):
            cmd, _, arg = prompt[1:].partition(" ")
            if cmd in ("good", "bad"):
                print("[Thanks, noted.]" if bot.record_feedback(cmd, arg.strip()) else "")
            elif cmd == "refine":
                print("[System message updated.]" if bot.refine_system_message() else "")
            elif cmd == "revert":
                print("[Reverted.]" if bot.revert_system_message() else "")
            elif cmd == "summarize":
                print("[Conversation summarized.]" if bot.summarize_history() else "[Nothing to summarize.]")
            elif cmd == "persona":
                print("[Persona changed.]" if bot.set_persona(arg.strip()) else "")
            elif cmd == "reasoning":
                bot.show_reasoning = arg.strip().lower() == "on"
                print(f"[Reasoning display {'on' if bot.show_reasoning else 'off'}.]")
            else:
                print("[Unknown command.]")
            continue
        print(f"\nSassy Chatbot: {bot.chat_completion(prompt)}\n")


if __name__ == "__main__":
    main()
