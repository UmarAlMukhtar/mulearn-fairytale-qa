import unittest

from scoring import normalize, score_answer


class ScoreAnswerTests(unittest.TestCase):
    def test_normalizes_case_articles_punctuation_and_spaces(self):
        self.assertEqual(normalize("  The RED,   fox! "), "red fox")

    def test_partial_match_counts_duplicate_words(self):
        scores = score_answer("run run red", ["run red red red"])
        self.assertEqual(scores["exact_match"], 0.0)
        self.assertAlmostEqual(scores["f1"], 4 / 7)

    def test_uses_best_reference(self):
        self.assertEqual(
            score_answer("A red fox!", ["fox", "the red fox"]),
            {"exact_match": 1.0, "f1": 1.0},
        )

    def test_empty_answers(self):
        self.assertEqual(score_answer("", ["The!"]), {"exact_match": 1.0, "f1": 1.0})
        self.assertEqual(score_answer("", ["fox"]), {"exact_match": 0.0, "f1": 0.0})
        self.assertEqual(score_answer("fox", [""]), {"exact_match": 0.0, "f1": 0.0})
