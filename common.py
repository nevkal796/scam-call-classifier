import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / "raw_data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RAW_DATASET_PATH = DATA_DIR / "dataset_raw.csv"
DATASET_PATH = DATA_DIR / "dataset.csv"

COLUMNS = ["text", "label", "scam_type", "source"]
LABELS = ["legit", "human_scam", "ai_scam"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for name, i in LABEL2ID.items()}
SCAM_TYPES = [
    "irs",
    "tech_support",
    "bank_fraud",
    "romance",
    "package_delivery",
    "prize_lottery",
    "utility_shutoff",
]
NO_SCAM_TYPE = "none"
SEED = 42


def load_dataset(path=DATASET_PATH):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if "group" not in df.columns:
        df["group"] = df.index.astype(str)
    df = df[COLUMNS + ["group"]].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip() != ""]
    df["scam_type"] = df["scam_type"].fillna(NO_SCAM_TYPE).astype(str)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def make_split(df, mode="random", holdout_type=None, holdout_source=None, test_size=0.2, seed=SEED):
    if mode == "random":
        folds = round(1 / test_size)
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, df["label"], df["group"]))
        train, test = df.iloc[train_idx], df.iloc[test_idx]
    elif mode == "holdout":
        if holdout_type is None:
            raise ValueError("holdout_type is required when mode is holdout")
        if holdout_type not in set(df["scam_type"]):
            raise ValueError(f"No rows with scam_type {holdout_type}")
        held = df["scam_type"] == holdout_type
        legit_groups = df.loc[df["label"] == "legit", "group"].drop_duplicates()
        test_groups = set(legit_groups.sample(frac=test_size, random_state=seed))
        test_mask = held | df["group"].isin(test_groups)
        train, test = df[~test_mask], df[test_mask]
    elif mode == "source":
        if holdout_source is None:
            raise ValueError("holdout_source is required when mode is source")
        if holdout_source not in set(df["source"]):
            raise ValueError(f"No rows with source {holdout_source}")
        held = df["source"] == holdout_source
        train, test = df[~held], df[held]
    elif mode == "full":
        train, test = df, df.iloc[0:0]
    else:
        raise ValueError(f"Unknown split mode: {mode}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def evaluate(y_true, y_pred):
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "labels": LABELS,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {
            name: {
                "precision": report[name]["precision"],
                "recall": report[name]["recall"],
                "f1": report[name]["f1-score"],
                "support": int(report[name]["support"]),
            }
            for name in LABELS
        },
        "confusion_matrix": matrix.tolist(),
    }


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2)


def run_name(model, mode, holdout=None):
    return f"{model}_{mode}" if holdout is None else f"{model}_{mode}_{holdout}"
