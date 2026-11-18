import argparse
import json
import random
import zipfile

import pandas as pd
from huggingface_hub import hf_hub_download

from common import COLUMNS, DATA_DIR, NO_SCAM_TYPE, RAW_DIR, SEED

REPO = "AIxBlock/92k-real-world-call-center-scripts-english"
ARCHIVES = {
    "customer_service_general_inbound.zip": "aixblock_inbound",
    "insurance_outbound.zip": "aixblock_outbound",
}
MIN_WORDS = 40


def fetch(archive):
    base = RAW_DIR / "aixblock"
    out = base / archive.replace(".zip", "")
    if out.exists() and any(out.rglob("*_transcript.json")):
        return out
    path = hf_hub_download(REPO, archive, repo_type="dataset", local_dir=str(base / "zips"))
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            target = (out / name).resolve()
            if not str(target).startswith(str(out.resolve())):
                raise SystemExit(f"Unsafe path in archive: {name}")
        z.extractall(out)
    return out


def collect(folder, n, rng):
    files = [f for f in folder.rglob("*_transcript.json") if "__MACOSX" not in str(f)]
    rng.shuffle(files)
    texts = []
    for f in files:
        with open(f, encoding="utf8") as fh:
            text = json.load(fh).get("text", "").strip()
        if len(text.split()) >= MIN_WORDS:
            texts.append(text)
        if len(texts) == n:
            break
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_source", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(DATA_DIR / "legit.csv"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for archive, source in ARCHIVES.items():
        texts = collect(fetch(archive), args.n_per_source, rng)
        print(f"{source}: kept {len(texts)} calls")
        rows += [(t, "legit", NO_SCAM_TYPE, source) for t in texts]

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} legit rows to {args.out}")


if __name__ == "__main__":
    main()
