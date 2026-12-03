from unittest import TestCase

from data import assert_story_disjoint, normalize_record, select_subset


class DataTests(TestCase):
    record = {
        "story_name": " Sparrow ",
        "content": " The sparrow hid the seed. ",
        "question": " What did the sparrow hide? ",
        "answer": " The seed. ",
    }

    def test_normalization_preserves_question_and_answer_roles(self):
        expected = {
            "source_index": 12,
            "story_name": "Sparrow",
            "content": "The sparrow hid the seed.",
            "question": "What did the sparrow hide?",
            "answers": ["The seed."],
        }
        self.assertEqual(normalize_record(self.record, 12), expected)
        alternate = dict(self.record, answer=[" The seed. ", " A seed. "])
        self.assertEqual(
            normalize_record(alternate, 12), dict(expected, answers=["The seed.", "A seed."])
        )

    def test_normalization_rejects_invalid_fields(self):
        cases = [
            ("story_name", None),
            ("content", 3),
            ("question", " \t "),
            ("answer", []),
            ("answer", " "),
            ("answer", ["seed", 3]),
            ("answer", ["seed", " "]),
            ("answer", {"text": "seed"}),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    normalize_record(dict(self.record, **{field: value}), 4)

    def test_subset_is_deterministic_and_preserves_source_order(self):
        rows = [{"source_index": index} for index in range(10)]
        subset = select_subset(rows, 4, 42)
        self.assertEqual([row["source_index"] for row in subset], [0, 1, 4, 9])
        self.assertEqual(select_subset(rows, 4, 42), subset)
        self.assertEqual(select_subset(rows, len(rows), 42), rows)
        self.assertEqual(rows, [{"source_index": index} for index in range(10)])
        for limit in (0, 11):
            with self.assertRaisesRegex(ValueError, "limit"):
                select_subset(rows, limit, 42)

    def test_story_disjointness_compares_all_splits(self):
        splits = {
            "train": [{"story_name": "Sparrow"}, {"story_name": "Sparrow"}],
            "valid": [{"story_name": "Fox"}],
            "test": [{"story_name": "Bear"}],
        }
        assert_story_disjoint(splits)
        splits["test"].append({"story_name": "Fox"})
        with self.assertRaisesRegex(ValueError, "valid and test"):
            assert_story_disjoint(splits)
