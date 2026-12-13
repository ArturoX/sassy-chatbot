# Sassy Chatbot: a tested conversation manager for the Claude API

[![tests](https://github.com/ArturoX/sassy-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/ArturoX/sassy-chatbot/actions/workflows/tests.yml)

A small chatbot built around one class, `ConversationManager`, that keeps a conversation
alive across restarts, stays inside a token budget, switches personas, and fails
politely. The chat is the toy; the point of the project is the engineering around it:
**how I tested LLM behaviour, what broke, and how I found out.**

```text
$ python ConversationManager.py --history-file ana.json
You: My name is Ana and I love sailing. Reply in one short sentence.
Sassy Chatbot: Hi Ana, sailing is a wonderful hobby, though I'll admit I'm a bit jealous
since my only experience with water is the occasional spilled coffee.
You: quit

$ python ConversationManager.py --history-file ana.json        # restart
You: What is my name and what do I love? One short sentence.
Sassy Chatbot: Your name is Ana, and you love sailing, which I'd tease you about ...
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env                 # then put your ANTHROPIC_API_KEY in it
python ConversationManager.py --history-file chat.json --max-history-tokens 3000
```

Commands inside the chat: `/good [why]`, `/bad [why]`, `/refine`, `/revert`, `/summarize`,
`/persona <sassy|formal|pirate|reasoner>`, `/reasoning on|off`.

## What it does

| Area | Behaviour |
|---|---|
| **Persistence** | The history is saved as JSON after every reply and reloaded on start. A missing, corrupt or wrongly shaped file starts a fresh conversation with a short warning. |
| **Token budget** | Over the limit, it first **summarizes** old turns (recursively: the old summary is merged into the new one), and only then drops the oldest messages. Enforced before the call and after the reply. |
| **Error handling** | `chat_completion` never raises. Invalid key, unknown model, rate limit, no network, refusal and "ran out of tokens" each give a specific, plain-language message, and the unanswered prompt is rolled back. Warnings never include file paths or raw exception text. |
| **Prompting techniques** | Chain-of-thought persona (working hidden by default), delimited prompts (`build_structured_prompt`), answers that quote and cite reference documents (`ask_with_reference`). |
| **Feedback loop** | `/good` and `/bad` ratings are stored; `/refine` asks the model to rewrite the system message from them; `/revert` undoes it. Nothing changes unless you ask. |

## Design decisions

- **The system message is not part of the history.** The API takes it as a separate `system=` parameter, so the history holds only user and assistant turns.
- **Errors become reply text, not exceptions.** The chat loop cannot crash, and the caller always gets something it can print.
- **Summarize before forgetting.** Dropping old messages loses facts; a summary keeps them. Trimming is the fallback.
- **Reasoning is a visible `<steps>` block that the code strips, not hidden `<thinking>` tags.** Asking for hidden reasoning made the model refuse (see below).
- **The feedback loop is manual and reversible.** An automatic rewrite of the system prompt would be hard to audit.
- **One module, no framework.** About 450 lines, one dependency besides dotenv, easy to read in one sitting.

## How it is tested

Three layers, each answering a different question:

| Layer | Where | Question | Cost |
|---|---|---|---|
| **Unit tests** (23, mocked API) | `tests/` | Is the logic right: persistence, trimming, summaries, citations, feedback, errors, CLI? | Free, 0.3 s |
| **Mutation check** (21 deliberate bugs) | `mutation_check.py` | Would the tests notice if I broke it? | Free, about 2 minutes |
| **Live evaluation** (16 checks, real API) | `evals/` | Does the real model behave? | A few cents |

```bash
python -m unittest discover -s tests -t .     # unit tests
python mutation_check.py                      # break the code on purpose, expect failures
python -m evals.evaluate_chatbot              # live checks (needs an API key)
```

The mutation check applies one bug at a time to a copy of the code (for example "do not
save after a reply", "do not detect a refusal") and fails if the suite stays green.
The first run caught **8 of 20** bugs, which exposed behaviours I had believed were tested
and were not. After adding tests it catches all of them. Two of those tests were
themselves wrong, and the mutation check is what showed it.

## What broke, and how I found out

These were found by running against the real model, then pinned down with a test:

| Finding | Cause | Fix |
|---|---|---|
| Replies came back empty or as `<th` | Asking for hidden `<thinking>` / `<scratchpad>` tags made the model **refuse** (`stop_reason: refusal`) | Visible `<steps>` section stripped by the code; refusals handled explicitly |
| A short message got "can't generate a response" | The model spends part of `max_tokens` on hidden thinking; at 512 nothing was left for the reply | Default 2048, and a clear "ran out of room" message |
| History ended a turn over its token budget | Budget was only enforced before the call, so the stored reply pushed it over | Enforce again after the reply |
| Wrong model name said "service problem, try again later" | A 404 was lumped in with server errors | Specific "model name wasn't found" message |
| Summaries dropped the user's facts | Summary prompt was too loose and the output limit too low | Facts the user stated come first; larger limit |
| A test claimed a persona failed | My check compared "lucia" with "Lucía" | Accent-insensitive comparison (the bug was in the test) |

Live evaluation went from **13/16 to 16/16** (raw output in `evals/results/`). In a longer
recall test the bot still remembered a name, city, pet, budget and allergy after two
rounds of summarization.

## Limitations

- The live checks are keyword-based on a handful of prompts. They are a smoke test, not a benchmark.
- The comparison of delimited vs free-form prompts used one prompt and showed no difference. It proves nothing yet.
- The feedback loop ran once, on two ratings. I did not measure whether it improves answers.
- Conversations longer than about ten turns were not exercised.
- Token counts use the API when available and a rough 4-characters-per-token estimate otherwise.
- CI runs the offline tests and the mutation check only. The live evaluation needs an API key and is run by hand.

## How it was built

I built this with an AI coding assistant, directing it with requirement lists from a course,
then testing and correcting it: build, test against the real model, find failures, fix,
and retrofit tests. One real correction: the assistant
called "no occasional dramatic sigh" in the default prompt a typo; I had written it on
purpose because the model sighed on every reply. The assistant should have asked.
