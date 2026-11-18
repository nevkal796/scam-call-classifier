import argparse

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common import DATASET_PATH, RESULTS_DIR, SEED, save_json


def mask_content(texts):
    return [" ".join(t if t in ENGLISH_STOP_WORDS else "x" for t in s.split()) for s in texts]


def length_features(texts):
    words = [s.split() for s in texts]
    return np.array([[len(w), len(s), np.mean([len(t) for t in w])] for w, s in zip(words, texts)])


def build_models():
    return {
        "full_text": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "style_only": make_pipeline(
            FunctionTransformer(mask_content),
            TfidfVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=r"\S+", sublinear_tf=True),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "length_only": make_pipeline(
            FunctionTransformer(length_features),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "majority": DummyClassifier(strategy="most_frequent"),
    }


def score(model, texts, y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = cross_val_predict(model, texts, y, groups=groups, cv=cv)
    classes = sorted(set(y))
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "recall_per_source": dict(zip(classes, recall_score(y, pred, labels=classes, average=None))),
    }


def top_features(texts, y, k=12):
    model = build_models()["full_text"]
    model.fit(texts, y)
    vocab = np.array(model[0].get_feature_names_out())
    coefs = model[1].coef_
    if coefs.shape[0] == 1:
        coefs = np.vstack([-coefs[0], coefs[0]])
    return {c: vocab[np.argsort(coefs[i])[::-1][:k]].tolist() for i, c in enumerate(model[1].classes_)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATASET_PATH))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--style_threshold", type=float, default=0.70)
    parser.add_argument("--length_threshold", type=float, default=0.45)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    report = {"thresholds": {"style": args.style_threshold, "length": args.length_threshold}}
    report["all_labels"] = analyze(df, args, "all labels together")
    for label in sorted(set(df["label"])):
        subset = df[df["label"] == label]
        if subset["source"].nunique() >= 2:
            report[f"within_{label}"] = analyze(subset, args, f"within {label}")
    save_json(report, RESULTS_DIR / "leakage_check.json")
    print(f"Saved {RESULTS_DIR / 'leakage_check.json'}")


def analyze(df, args, title):
    texts = df["text"].astype(str).tolist()
    y = df["source"].to_numpy()
    groups = df["group"].to_numpy()
    sources = sorted(set(y))
    chance = 1 / len(sources)

    results = {name: score(m, texts, y, groups, args.seed) for name, m in build_models().items()}
    shuffled = np.random.default_rng(args.seed).permutation(y)
    results["shuffled_labels"] = score(build_models()["full_text"], texts, shuffled, groups, args.seed)

    print(f"\n== {title}: predicting source from text, {len(sources)} sources, {len(df)} windows, chance macro F1 about {chance:.2f}")
    for name, r in results.items():
        print(f"{name:16s} accuracy {r['accuracy']:.3f}  macro F1 {r['macro_f1']:.3f}")

    flags = []
    if results["style_only"]["macro_f1"] >= args.style_threshold:
        flags.append(f"Style only features predict the source with macro F1 {results['style_only']['macro_f1']:.2f}, at or above {args.style_threshold}")
    if results["length_only"]["macro_f1"] >= args.length_threshold:
        flags.append(f"Length only features predict the source with macro F1 {results['length_only']['macro_f1']:.2f}, at or above {args.length_threshold}")
    for flag in flags:
        print(f"FLAG: {flag}")
    if not flags:
        print("No flag raised by the style or length checks")

    features = top_features(texts, y)
    print("Top tokens by source from the full text model:")
    for source, toks in features.items():
        print(f"  {source}: {', '.join(toks)}")
    return {
        "n_windows": len(df),
        "sources": sources,
        "chance_macro_f1": chance,
        "results": results,
        "flags": flags,
        "top_tokens": features,
    }


if __name__ == "__main__":
    main()
