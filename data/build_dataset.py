import argparse
import sys

import pandas as pd

from common import COLUMNS, DATA_DIR, RAW_DATASET_PATH

REQUIRED = {
    "legit": DATA_DIR / "legit.csv",
    "human_scam": DATA_DIR / "human_scam.csv",
    "ai_scam": DATA_DIR / "ai_scam.csv",
}
OPTIONAL = {
    "ai_legit": DATA_DIR / "ai_legit.csv",
    "extra_sources": DATA_DIR / "extra_sources.csv",
}


def read_part(name, path):
    part = pd.read_csv(path)
    if "group" not in part.columns:
        part["group"] = name + "_" + part.index.astype(str)
    return part[COLUMNS + ["group"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow_partial", action="store_true")
    parser.add_argument("--out", default=str(RAW_DATASET_PATH))
    args = parser.parse_args()

    frames, missing = [], []
    for name, path in REQUIRED.items():
        if path.exists():
            frames.append(read_part(name, path))
        else:
            missing.append(name)
    if missing:
        print(f"Missing classes: {', '.join(missing)}")
        if not args.allow_partial:
            print("Not writing a combined file. Build the missing parts or pass allow_partial.")
            sys.exit(1)
    for name, path in OPTIONAL.items():
        if path.exists():
            frames.append(read_part(name, path))
        else:
            print(f"Optional part not found, skipping: {path.name}")

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(df.groupby(["label", "source"]).size().to_string())


if __name__ == "__main__":
    main()
