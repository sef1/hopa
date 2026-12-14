#!/usr/bin/env python3
"""Offline tests for answer_forward.answer_to_forward (no android_world import)."""
import unittest

import answer_forward


class AnswerForwardTests(unittest.TestCase):
    def test_empty_answer_returns_none(self):
        self.assertIsNone(answer_forward.answer_to_forward({"answer": "", "error": None}))

    def test_missing_answer_returns_none(self):
        self.assertIsNone(answer_forward.answer_to_forward({"error": None}))

    def test_none_done_returns_none(self):
        self.assertIsNone(answer_forward.answer_to_forward(None))

    def test_error_skips_status_prose(self):
        # awbridge emits "I kept repeating..." prose on a failed UI-action task, with a
        # non-None error. That must never be forwarded as an answer.
        self.assertIsNone(answer_forward.answer_to_forward(
            {"answer": "I kept repeating the same step, so I stopped.", "error": "repeated action: ui.tap"}))

    def test_status_prose_with_none_error_skipped(self):
        # VLM loop/step messages carry error=None but are not real answers.
        for msg in (
            "MAI-UI-2B repeated the same action on an unchanged screen; stopping.",
            "MAI-UI-2B reached its step cap.",
            "Stopped: reached MAI-UI-2B max_steps.",
            "Task completed.",
            "step limit",
            "Done.",
        ):
            self.assertIsNone(answer_forward.answer_to_forward({"answer": msg, "error": None}), msg)

    def test_real_answer_forwarded(self):
        self.assertEqual(
            answer_forward.answer_to_forward({"answer": "Pay Rent", "error": None}), "Pay Rent")

    def test_answer_stripped(self):
        self.assertEqual(
            answer_forward.answer_to_forward({"answer": "  Pay Rent  ", "error": None}), "Pay Rent")


if __name__ == "__main__":
    unittest.main(verbosity=1)
