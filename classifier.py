import joblib
import numpy as np

from common import LABELS


class BaselineClassifier:
    def __init__(self, path):
        self.model = joblib.load(path)
        classes = list(self.model.classes_)
        self.order = [classes.index(name) if name in classes else None for name in LABELS]

    def predict_proba(self, texts):
        raw = self.model.predict_proba(list(texts))
        out = np.zeros((len(raw), len(LABELS)))
        for i, j in enumerate(self.order):
            if j is not None:
                out[:, i] = raw[:, j]
        return out


class TransformerClassifier:
    def __init__(self, path, max_len=256, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.max_len = max_len
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict_proba(self, texts):
        texts = list(texts)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(
                    texts[i : i + self.batch_size],
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                out.append(self.torch.softmax(self.model(**enc).logits, dim=-1).numpy())
        return np.vstack(out)


def load_classifier(kind, path):
    if kind == "baseline":
        return BaselineClassifier(path)
    if kind == "transformer":
        return TransformerClassifier(path)
    raise ValueError(f"Unknown model kind: {kind}")


def predict_labels(classifier, texts):
    return [LABELS[i] for i in classifier.predict_proba(texts).argmax(axis=1)]
