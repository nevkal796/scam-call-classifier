import tempfile
import unittest
from pathlib import Path

import pandas as pd

from common import LABELS, evaluate, load_dataset, make_split


def sample_frame():
    rows = []
    for label_index, label in enumerate(LABELS):
        for call in range(20):
            scam_type = "none" if label == "legit" else ("irs" if call % 2 else "romance")
            source = f"source_{call % 3}"
            for window in range(3):
                rows.append((f"{label} call {call} window {window}", label, scam_type, source, f"{label_index}_{call}"))
    return pd.DataFrame(rows, columns=["text", "label", "scam_type", "source", "group"])


class SplitTests(unittest.TestCase):
    def test_random_split_keeps_each_call_on_one_side(self):
        train, test = make_split(sample_frame(), "random")
        self.assertTrue(len(train) and len(test))
        self.assertFalse(set(train["group"]) & set(test["group"]))

    def test_held_out_scam_type_never_appears_in_training(self):
        train, test = make_split(sample_frame(), "holdout", holdout_type="irs")
        self.assertNotIn("irs", set(train["scam_type"]))
        self.assertIn("legit", set(test["label"]))
        self.assertFalse(set(train["group"]) & set(test["group"]))

    def test_held_out_source_is_the_whole_test_set(self):
        train, test = make_split(sample_frame(), "source", holdout_source="source_1")
        self.assertEqual(set(test["source"]), {"source_1"})
        self.assertNotIn("source_1", set(train["source"]))

    def test_unknown_scam_type_is_rejected(self):
        with self.assertRaises(ValueError):
            make_split(sample_frame(), "holdout", holdout_type="missing")


class DatasetTests(unittest.TestCase):
    def write(self, rows):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "data.csv"
        pd.DataFrame(rows, columns=["text", "label", "scam_type", "source"]).to_csv(path, index=False)
        return path

    def test_duplicate_texts_are_removed(self):
        path = self.write([("same words", "legit", "none", "a"), ("same words", "legit", "none", "b")])
        self.assertEqual(len(load_dataset(path)), 1)

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            load_dataset(self.write([("words", "spam", "none", "a")]))


class EvaluateTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result = evaluate(LABELS, LABELS)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


if __name__ == "__main__":
    unittest.main()
