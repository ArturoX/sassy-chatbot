"""Command-line option parsing (offline)."""
import contextlib
import io
import unittest

from ConversationManager import parse_args


class CliTests(unittest.TestCase):
    def test_defaults_start_a_new_unlimited_conversation(self):
        args = parse_args([])
        self.assertIsNone(args.history_file)
        self.assertIsNone(args.max_history_tokens)

    def test_resume_a_conversation_with_a_token_budget(self):
        args = parse_args(["--history-file", "chat.json", "--max-history-tokens", "3000"])
        self.assertEqual(args.history_file, "chat.json")
        self.assertEqual(args.max_history_tokens, 3000)

    def test_non_positive_budget_is_rejected(self):
        for bad in ("0", "-5", "abc"):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["--max-history-tokens", bad])


if __name__ == "__main__":
    unittest.main()
