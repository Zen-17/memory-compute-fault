from __future__ import annotations

import unittest

from src.evaluate import CandidateScore, pick_prediction
from src.prompts import (
    LETTERS_4,
    commonsense_qa_prompt,
    hellaswag_context,
    letter_candidates,
    mmlu_prompt,
)
from src.stats import accuracy_summary, attach_clean_baseline


class TestPrompts(unittest.TestCase):
    def test_commonsense_qa(self):
        prompt = commonsense_qa_prompt("Why is the sky blue?", ["a", "b", "c", "d", "e"])
        self.assertIn("Why is the sky blue?", prompt)
        self.assertTrue(prompt.endswith("Answer:"))
        self.assertEqual(letter_candidates(["A", "B"])[0], " A")

    def test_mmlu(self):
        prompt = mmlu_prompt("2+2?", ["1", "2", "3", "4"], ["Question: 1+1?\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer: B"])
        self.assertIn("Question: 2+2?", prompt)
        self.assertIn("Answer: B", prompt)
        self.assertEqual(len(LETTERS_4), 4)

    def test_hellaswag_space(self):
        ctx = hellaswag_context("A man walks into a bar", "and sits down")
        self.assertTrue(ctx.endswith(" "))
        self.assertIn("and sits down", ctx)


class TestScoringRules(unittest.TestCase):
    def test_pick_letter(self):
        scores = [
            CandidateScore(0, 1, -1.0, -1.0, True),
            CandidateScore(1, 1, -0.2, -0.2, True),
            CandidateScore(2, 1, -0.5, -0.5, True),
        ]
        pred, ok = pick_prediction(scores, use_normalized=False)
        self.assertTrue(ok)
        self.assertEqual(pred, 1)

    def test_hellaswag_normalized(self):
        scores = [
            CandidateScore(0, 4, -4.0, -1.0, True),
            CandidateScore(1, 2, -2.2, -1.1, True),
        ]
        pred, ok = pick_prediction(scores, use_normalized=True)
        self.assertTrue(ok)
        self.assertEqual(pred, 0)

    def test_nonfinite_rejected(self):
        scores = [CandidateScore(0, 1, float("nan"), float("-inf"), False)]
        pred, ok = pick_prediction(scores, use_normalized=False)
        self.assertFalse(ok)
        self.assertIsNone(pred)


class TestAccuracyTables(unittest.TestCase):
    def test_delta_from_clean(self):
        rows = [
            {"benchmark": "mmlu", "sample_id": "a", "ber": 0.0, "scheme": "unprotected",
             "realization_id": 0, "prediction": "1", "correct": True, "numerical_failure": False},
            {"benchmark": "mmlu", "sample_id": "a", "ber": 1e-5, "scheme": "unprotected",
             "realization_id": 1, "prediction": "0", "correct": False, "numerical_failure": False},
        ]
        tagged = attach_clean_baseline(rows)
        faulty = [r for r in tagged if r["ber"] != 0.0][0]
        self.assertTrue(faulty["prediction_changed"])
        self.assertTrue(faulty["harmful_sdc"])
        table = accuracy_summary(tagged)
        self.assertEqual(len(table), 2)
