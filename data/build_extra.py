import argparse

import pandas as pd
from huggingface_hub import hf_hub_download

from common import COLUMNS, DATA_DIR, NO_SCAM_TYPE, RAW_DIR, SEED

SOURCES = [
    {
        "repo": "BothBosu/multi-agent-scam-conversation",
        "file": "agent_conversation_all.csv",
        "source": "bothbosu_agents",
        "label_column": "labels",
        "scam_label": "ai_scam",
    },
    {
        "repo": "BothBosu/scam-dialogue",
        "file": "scam-dialogue_all.csv",
        "source": "bothbosu_single",
        "label_column": "label",
        "scam_label": "ai_scam",
    },
    {
        "repo": "shakeleoatmeal/phone-scam-detection-synthetic",
        "file": "data/train-00000-of-00001.parquet",
        "source": "llama8b_synthetic",
        "label_column": "label",
        "scam_label": "ai_scam",
    },
    {
        "repo": "BothBosu/youtube-scam-conversations",
        "file": "youtube_scam_conversations.csv",
        "source": "youtube_conversations",
        "label_column": "labels",
        "scam_label": "human_scam",
    },
]
TYPE_MAP = {
    "support": "tech_support",
    "reward": "prize_lottery",
    "ssn": "ssn",
    "refund": "refund",
}


def load(spec):
    path = hf_hub_download(
        spec["repo"], spec["file"], repo_type="dataset", local_dir=str(RAW_DIR / "extra" / spec["repo"].replace("/", "_"))
    )
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def convert(df, spec, cap, seed):
    is_scam = df[spec["label_column"]].astype(int) == 1
    frames = []
    for flag, label in ((True, spec["scam_label"]), (False, "legit")):
        part = df[is_scam == flag]
        if len(part) > cap:
            part = part.sample(cap, random_state=seed)
        frames.append(
            pd.DataFrame(
                {
                    "text": part["dialogue"].astype(str).values,
                    "label": label,
                    "scam_type": [TYPE_MAP.get(t, t) for t in part["type"]] if flag else NO_SCAM_TYPE,
                    "source": spec["source"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap_per_label", type=int, default=300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(DATA_DIR / "extra_sources.csv"))
    args = parser.parse_args()

    frames = []
    for spec in SOURCES:
        out = convert(load(spec), spec, args.cap_per_label, args.seed)
        print(f"{spec['source']}: {out.groupby('label').size().to_dict()}")
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    df["group"] = df["source"] + "_" + df.index.astype(str)
    df[COLUMNS + ["group"]].to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
