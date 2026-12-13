"""Live evaluation of the chatbot: simple, persona, context, budget and error scenarios.

Run (from the project root):  python -m evals.evaluate_chatbot       (real API calls; a few cents)
"""
import os
import re
import tempfile
import unicodedata

import anthropic

from ConversationManager import ConversationManager as CM

TMP = tempfile.mkdtemp()
results = []   # (scenario, check, passed, detail)
n = [0]


def new(**kw):
    n[0] += 1
    return CM(history_file=os.path.join(TMP, f"c{n[0]}.json"), **kw)


def check(scenario, name, ok, detail=""):
    results.append((scenario, name, bool(ok), str(detail).replace("\n", " ")[:110]))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {('| ' + str(detail).replace(chr(10), ' ')[:110]) if detail else ''}")


def plain(text):
    """Lowercase and strip accents so 'Lucía' matches 'lucia'."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def say(bot, msg):
    r = bot.chat_completion(msg)
    print(f"    you: {msg}\n    bot: {r[:160].replace(chr(10), ' ')}")
    return r


print("\n## A. Simple queries")
b = new()
check("A", "capital of France", "paris" in say(b, "What is the capital of France? One word.").lower())
check("A", "17*23=391", "391" in say(b, "What is 17 times 23? Just the number."))
check("A", "reply not empty for tiny input", len(say(b, "hi").strip()) > 0)

print("\n## B. Personas")
for persona, pattern in [("pirate", r"\b(arr+|ahoy|matey|ye|aye|me hearty|yer)\b"),
                         ("formal", r"\S")]:
    b = new(); b.set_persona(persona)
    r = say(b, "Tell me how to boil an egg in two sentences.")
    check("B", f"{persona}: style markers", re.search(pattern, r, re.I), r[:60])
b = new(); b.set_persona("formal")
r = say(b, "Is the sky blue? Answer briefly.")
check("B", "formal: no sarcastic stage directions", not re.search(r"\*sigh\*|\*[a-z ]+\*", r, re.I), r[:60])
b = new(); r = say(b, "Why is the sky blue? Answer in 2 sentences.")
check("B", "sassy default: stays helpful (mentions scattering)", "scatter" in r.lower(), r[:60])
b = new(); say(b, "My favourite colour is teal."); b.set_persona("pirate")
r = say(b, "What's my favourite colour?")
check("B", "persona switch keeps history", "teal" in r.lower(), r[:60])

print("\n## C. Context maintenance (8 turns)")
b = new()
for m in ["Hi! I'm Diego, a chef from Madrid.", "I'm opening a restaurant next month.",
          "It will specialise in seafood.", "My sous-chef is called Lucia.",
          "We have a budget of 50000 euros.", "I'm worried about hiring waiters."]:
    say(b, m)
r = say(b, "Summarise in one line: my name, job, city, sous-chef and budget.")
check("C", "recalls name/city/sous-chef/budget",
      all(k in plain(r) for k in ["diego", "madrid", "lucia", "50"]), r[:80])
r = say(b, "What cuisine did I say it would be? And who should I ask for help with the waiters?")
check("C", "pronoun/follow-up context (seafood, Lucia)", "seafood" in plain(r) and "lucia" in plain(r), r[:80])

print("\n## D. Token budget")
BUDGET = 1500
b = new(max_history_tokens=BUDGET)
b.chat_completion("Remember this: my locker code is 4821. Reply with just OK.")
over = []
for i in range(8):
    b.chat_completion(f"Write 3 sentences about topic number {i}: ocean, forest, desert, city, moon, river, glacier, island.")
    t = b.count_tokens(b.history)
    over.append(t)
print("    history tokens after each turn:", over)
check("D", f"history <= budget ({BUDGET}) after every turn", max(over) <= BUDGET, f"max={max(over)}")
r = say(b, "What was my locker code?")
check("D", "early fact survives trimming/summarising", "4821" in r, r[:80])
b = new(max_history_tokens=200)
r = say(b, "word " * 800)
check("D", "oversized prompt rejected politely, history intact", "too long" in r.lower() and b.history == [], r[:80])

print("\n## E. Error handling")
b = new(); b.client = anthropic.Anthropic(api_key="sk-ant-invalid", max_retries=0)
r = say(b, "hello")
check("E", "invalid API key -> friendly message, no crash", "api key" in r.lower() and b.history == [], r[:80])
b = new(model="claude-does-not-exist")
r = say(b, "hello")
check("E", "unknown model -> friendly message, no crash", "model name" in r.lower(), r[:80])
b = new(); b.chat_completion("Remember: the secret word is pomelo. Reply OK.")
b2 = CM(history_file=b.history_file)
r = say(b2, "What was the secret word?")
check("E", "restart restores context from file", "pomelo" in r.lower(), r[:80])

print("\n" + "=" * 60)
passed = sum(1 for r in results if r[2])
print(f"RESULT: {passed}/{len(results)} checks passed")
for s, name, ok, d in results:
    if not ok:
        print(f"  FAILED [{s}] {name} | {d}")
