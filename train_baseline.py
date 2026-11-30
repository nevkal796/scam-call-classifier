import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import (
    DATASET_PATH,
    RESULTS_DIR,
    SEED,
    evaluate,
    load_dataset,
    make_split,
    run_name,
    save_json,
)


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATASET_PATH))
    parser.add_argument("--split", choices=["random", "holdout", "source", "full"], default="random")
    parser.add_argument("--holdout_type", default=None)
    parser.add_argument("--holdout_source", default=None)
    parser.add_argument("--save_model", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = load_dataset(args.data)
    train, test = make_split(df, args.split, args.holdout_type, args.holdout_source, seed=args.seed)

    model = build_model()
    model.fit(train["text"], train["label"])
    if args.save_model:
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.save_model)
        print(f"Saved model trained on {len(train)} windows to {args.save_model}")
    if len(test) == 0:
        return

    preds = model.predict(test["text"])
    holdout = args.holdout_type or args.holdout_source
    name = run_name("baseline", args.split, holdout)
    result = evaluate(test["label"], preds)
    result.update(
        {
            "model": "tfidf_logreg",
            "split": args.split,
            "holdout": holdout,
            "n_train": len(train),
            "n_test": len(test),
        }
    )
    save_json(result, RESULTS_DIR / f"{name}.json")
    test.assign(pred=preds).to_csv(RESULTS_DIR / f"predictions_{name}.csv", index=False)
    print(f"{name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
