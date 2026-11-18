import argparse
from pathlib import Path

import pandas as pd

from common import RESULTS_DIR

PREVIEW_CHARS = 350


def load_predictions(paths):
    frames = []
    for path in paths:
        run = Path(path).stem.replace("predictions_", "")
        df = pd.read_csv(path)
        df.insert(0, "run", run)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--max_examples", type=int, default=5)
    parser.add_argument("--out", default=str(RESULTS_DIR / "error_analysis.md"))
    parser.add_argument("--csv", default=str(RESULTS_DIR / "misclassified.csv"))
    args = parser.parse_args()

    paths = args.runs or sorted(str(p) for p in RESULTS_DIR.glob("predictions_*.csv"))
    if not paths:
        raise SystemExit("No prediction files found. Train a model first.")
    df = load_predictions(paths)
    wrong = df[df["label"] != df["pred"]].copy()
    wrong["confusion"] = wrong["label"] + " predicted as " + wrong["pred"]
    wrong.to_csv(args.csv, index=False)

    lines = ["# Error analysis", ""]
    for run, run_df in df.groupby("run"):
        run_wrong = wrong[wrong["run"] == run]
        lines += [f"## {run}", "", f"{len(run_wrong)} errors out of {len(run_df)} windows ({len(run_wrong) / len(run_df):.1%})", ""]
        if run_wrong.empty:
            continue
        for confusion, group in run_wrong.groupby("confusion"):
            lines += [f"### {confusion}: {len(group)} windows", ""]
            by_source = group["source"].value_counts().to_dict()
            by_type = group["scam_type"].value_counts().to_dict()
            lines += [f"By source: {by_source}", "", f"By scam type: {by_type}", ""]
            for _, row in group.sample(min(args.max_examples, len(group)), random_state=0).iterrows():
                text = row["text"][:PREVIEW_CHARS].replace("\n", " ")
                lines += [f"- source {row['source']}, scam type {row['scam_type']}, call {row['group']}", f"  {text}", ""]
    Path(args.out).write_text("\n".join(lines), encoding="utf8")

    summary = wrong.groupby(["run", "confusion"]).size().rename("count").reset_index()
    print(summary.to_string(index=False))
    print(f"Wrote {args.out} and {args.csv}")


if __name__ == "__main__":
    main()
