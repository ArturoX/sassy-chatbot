"""Persistence tests for ConversationManager (no network: the API client is mocked).

Run (from the project root):  python -m unittest discover -s tests -t .
"""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
from ConversationManager import ConversationManager


def fake_client():
    """Stand-in for anthropic.Anthropic; echoes how many messages it received."""
    def create(**kw):
        n = len(kw["messages"])
        return NS(content=[NS(type="text", text=f"reply (saw {n} msgs)")])
    return NS(messages=NS(create=create))


def make_bot(path, **kw):
    bot = ConversationManager(history_file=path, **kw)
    bot.client = fake_client()
    return bot


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "chat.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_missing_file_starts_empty(self):
        self.assertEqual(make_bot(self.path).history, [])

    def test_history_saved_after_each_interaction(self):
        bot = make_bot(self.path)
        bot.chat_completion("hello")
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)), 2)
        bot.chat_completion("again")
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), bot.history)

    def test_history_restored_after_restart(self):
        first = make_bot(self.path)
        first.chat_completion("my name is Ana")
        first.chat_completion("what's my name?")
        restarted = make_bot(self.path)  # simulated restart
        self.assertEqual(restarted.history, first.history)
        self.assertEqual(len(restarted.history), 4)
        # the model receives the old context plus the new prompt (5 messages)
        self.assertIn("saw 5 msgs", restarted.chat_completion("still there?"))

    def test_corrupt_file_starts_empty(self):
        with open(self.path, "w") as f:
            f.write("{not json")
        self.assertEqual(make_bot(self.path).history, [])

    def test_wrong_structure_starts_empty(self):
        with open(self.path, "w") as f:
            json.dump({"role": "user"}, f)
        self.assertEqual(make_bot(self.path).history, [])

    def test_default_file_name_is_unique_and_timestamped(self):
        a, b = ConversationManager(), ConversationManager()
        self.assertNotEqual(a.history_file, b.history_file)
        self.assertRegex(a.history_file, r"^conversation_\d{8}_\d{6}_\d{6}\.json$")

    def test_failed_call_is_not_saved(self):
        bot = make_bot(self.path)
        bot.chat_completion("ok")
        def boom(**kw):
            raise RuntimeError("down")
        bot.client = NS(messages=NS(create=boom))
        bot.chat_completion("fails")
        self.assertEqual(len(make_bot(self.path).history), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
