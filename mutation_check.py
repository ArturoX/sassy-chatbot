"""Mutation check: break the code on purpose and confirm the test suite notices.

For each mutation we copy the project to a temp folder, apply ONE deliberate bug to
ConversationManager.py, and run the offline tests. A mutation that the tests do not
catch ("SURVIVED") means a behaviour is not really tested.

Run:  python mutation_check.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ROOT, "ConversationManager.py")

# (name, text to find, replacement) - each `old` must occur exactly once
MUTATIONS = [
    ("history is not saved after a reply",
     "        self.enforce_token_budget()  # keep the stored history within budget too\n        self.save_conversation_history()\n",
     "        self.enforce_token_budget()  # keep the stored history within budget too\n"),
    ("budget not re-enforced after the reply",
     "        self.enforce_token_budget()  # keep the stored history within budget too\n", ""),
    ("failed call leaves the prompt in history",
     "            self.history.pop()  # don't keep a prompt that got no answer\n", ""),
    ("model refusal not detected",
     'if getattr(response, "stop_reason", None) == "refusal":\n                raise _Refusal()',
     'if False:\n                raise _Refusal()'),
    ("out-of-tokens reply not detected",
     'if getattr(response, "stop_reason", None) == "max_tokens":\n                    raise _OutOfTokens()', 'if False:\n                    raise _OutOfTokens()'),
    ("unknown-model error not specific",
     "isinstance(e, anthropic.NotFoundError)", "False"),
    ("invalid API key not specific",
     "isinstance(e, anthropic.AuthenticationError)", "False"),
    ("rate limit not specific",
     "isinstance(e, anthropic.RateLimitError)", "False"),
    ("default max_tokens too small (hidden thinking eats it)",
     "max_tokens=2048,\n                 sys_msg", "max_tokens=512,\n                 sys_msg"),
    ("reasoning steps leak to the user",
     "        if self.show_reasoning:\n            return reply\n", "        return reply\n"),
    ("budget summarizes nothing before dropping",
     "                self.summarize_history()  # prefer compressing over forgetting\n", ""),
    ("trim can leave an assistant message first",
     'while len(self.history) > 1 and self.history[0]["role"] != "user":', "while False:"),
    ("delimiter content can close its own section",
     'text = str(content).replace(f"</{name}>", "")', "text = str(content)"),
    ("corrupt history file accepted",
     'if not isinstance(data, list) or not all(', "if False and not all("),
    ("summary is not merged recursively (old summary dropped)",
     "] + self.history[cut:]", "] + self.history[cut:][1:]"),
    ("refinement accepts output without the tags",
     'new = m.group(1).strip() if m else ""', 'new = m.group(1).strip() if m else text.strip()'),
    ("revert does nothing",
     "        self.sys_msg = self.sys_msg_versions.pop()\n", "        self.sys_msg_versions.pop()\n"),
    ("invalid rating accepted",
     'if rating not in ("good", "bad"):', 'if False:'),
    ("empty system message accepted",
     "if not isinstance(new_msg, str) or not new_msg.strip():", "if False:"),
    ("non-positive token budget accepted on the command line",
     "    if value <= 0:\n        raise argparse", "    if False:\n        raise argparse"),
    ("set_persona does not apply the persona",
     "            return self.update_system_message_in_history(PERSONAS[persona])", "            return True"),
]


def run_suite(workdir):
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                          cwd=workdir,
                          capture_output=True, text=True, timeout=120)
    return proc.returncode == 0


def main():
    source = open(SOURCE, encoding="utf-8").read()
    survivors = []
    for name, old, new in MUTATIONS:
        if source.count(old) != 1:
            print(f"  [BAD MUTATION] {name}: pattern found {source.count(old)} times")
            survivors.append(name)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(ROOT, "tests"), os.path.join(tmp, "tests"),
                            ignore=shutil.ignore_patterns("__pycache__"))
            with open(os.path.join(tmp, "ConversationManager.py"), "w", encoding="utf-8") as f:
                f.write(source.replace(old, new))
            passed = run_suite(tmp)
        print(f"  [{'SURVIVED' if passed else 'killed  '}] {name}")
        if passed:
            survivors.append(name)
    with tempfile.TemporaryDirectory() as tmp:  # sanity: the unmodified code must pass
        shutil.copytree(os.path.join(ROOT, "tests"), os.path.join(tmp, "tests"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(SOURCE, tmp)
        baseline = run_suite(tmp)
    print(f"\nbaseline (no mutation) passes: {baseline}")
    print(f"{len(MUTATIONS) - len(survivors)}/{len(MUTATIONS)} mutations caught")
    for s in survivors:
        print("  NOT CAUGHT:", s)
    return 0 if baseline and not survivors else 1


if __name__ == "__main__":
    sys.exit(main())
