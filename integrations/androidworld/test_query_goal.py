#!/usr/bin/env python3
"""Offline tests for query_goal.is_query_goal (no android_world import)."""
import unittest

import query_goal


class QueryGoalTests(unittest.TestCase):
    def test_query_goals(self):
        for g in (
            "What is my next upcoming event in Simple Calendar Pro? Answer with the title only. If there are multiples titles, format your answer in a comma separated list.",
            "How many to-dos do I have in the 'Ideas' folder in the Joplin app? Express your answer as just a single number.",
            "When is my next meeting?",
            "Who sent the latest message?",
            "Which folder has the most notes?",
            "Is there an event tomorrow?",
            "Is the note titled 'Shopping list' in the Joplin app marked as a todo item?",
            "Are there any tasks due today?",
            "Do I have any events next week?",
            "Does the note contain the word 'budget'?",
            "Did I complete the task yesterday?",
        ):
            self.assertTrue(query_goal.is_query_goal(g), g)

    def test_ui_action_goals(self):
        for g in (
            "Turn wifi off.",
            "Create a new contact for Hugo Pereira. Their number is +13920741751.",
            "Send a text message using Simple SMS Messenger to +16597910719 with message: Beauty is in the eye of the beholder.",
            "Delete the file q2a8_fancy_banana.mp3 from the Android filesystem.",
            "Take one photo.",
            "Set the screen brightness to max.",
            "Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss.",
            "Create a timer with 0 hours, 16 minutes, and 35 seconds. Do not start the timer.",
        ):
            self.assertFalse(query_goal.is_query_goal(g), g)


if __name__ == "__main__":
    unittest.main(verbosity=1)
