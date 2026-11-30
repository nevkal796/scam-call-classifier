import unittest

from classifier import load_classifier
from common import MODELS_DIR, ROOT

MODEL = MODELS_DIR / "baseline.joblib"


@unittest.skipUnless(MODEL.exists(), "no trained model yet, see Build a model in README.md")
class TrainedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from data.normalize import load_ner, normalize_texts

        paths = sorted((ROOT / "demo_examples").glob("*.txt"))
        cleaned = normalize_texts([path.read_text(encoding="utf8") for path in paths], load_ner())
        probs = load_classifier("baseline", str(MODEL)).predict_proba(cleaned)
        cls.scores = {path.stem: 1 - row[0] for path, row in zip(paths, probs)}

    def test_every_demo_scam_scores_above_every_normal_call(self):
        scams = [score for name, score in self.scores.items() if name.startswith("scam_")]
        normal = [score for name, score in self.scores.items() if name.startswith("legit_")]
        self.assertTrue(scams and normal)
        self.assertGreater(min(scams), max(normal), self.scores)


if __name__ == "__main__":
    unittest.main()
