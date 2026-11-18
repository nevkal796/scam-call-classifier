import argparse
import re
import unicodedata

import numpy as np
import pandas as pd

from common import COLUMNS, DATASET_PATH, RAW_DATASET_PATH, SEED

SPEAKER_PATTERN = re.compile(
    r"(?i)\b(caller|recipient|receiver|suspect|innocent|agent|customer|speaker\s*\d*|scammer|victim)\s*:\s*"
)
FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "hmm", "hm", "mm", "mhm", "mmhmm", "huh"}
CONTRACTION_RULES = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"\blet's\b"), "let us"),
    (re.compile(r"\by'all\b"), "you all"),
    (re.compile(r"\bo'clock\b"), "oclock"),
    (re.compile(r"\bma' ?am\b"), "maam"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"\b(it|that|there|here|what|who|he|she|how|where|when|why)'s\b"), r"\1 is"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
]
PERSON_TAG = re.compile(r"\[PERSON_NAME\]")
ANY_TAG = re.compile(r"\[[A-Z_]+\]")
NAME_MARK = "NAMEMARK"
NAME_WORD = "name"
OPENERS = re.compile(
    r"^(?:(?:hello|hi|hey|good morning|good afternoon|good evening|yeah|yes|okay|ok|um|uh|oh|alright|all right)\b\s*)+"
)
CHAR_MAP = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": " ",
    "—": " ",
    "…": " ",
}
MIN_WORDS = 100
MAX_WORDS = 200
WINDOWS_PER_CALL = {"legit": 3, "ai_scam": 3, "human_scam": 10}


def load_ner():
    import spacy

    return spacy.load("en_core_web_sm", disable=["parser", "attribute_ruler", "lemmatizer", "tagger"])


def prepare(text):
    for src, dst in CHAR_MAP.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = SPEAKER_PATTERN.sub("", text)
    text = PERSON_TAG.sub(NAME_MARK, text)
    text = ANY_TAG.sub(" ", text)
    return text


def mask_people(texts, nlp):
    out = []
    for doc in nlp.pipe(texts, batch_size=16):
        pieces, last = [], 0
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                pieces.append(doc.text[last:ent.start_char])
                pieces.append(f" {NAME_MARK} ")
                last = ent.end_char
        pieces.append(doc.text[last:])
        out.append("".join(pieces))
    return out


def flatten(text):
    text = text.lower().replace(NAME_MARK.lower(), NAME_WORD)
    for pattern, replacement in CONTRACTION_RULES:
        text = pattern.sub(replacement, text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    tokens = [t for t in text.split() if t not in FILLERS]
    tokens = [t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1]]
    return OPENERS.sub("", " ".join(tokens)).strip()


def normalize_texts(texts, nlp):
    prepared = [prepare(t) for t in texts]
    return [flatten(t) for t in mask_people(prepared, nlp)]


def cut_windows(tokens, rng):
    n = len(tokens)
    windows, pos = [], 0
    while n - pos >= MIN_WORDS:
        remaining = n - pos
        if remaining <= MAX_WORDS:
            end = n
        else:
            size = int(rng.integers(MIN_WORDS, MAX_WORDS + 1))
            if remaining - size < MIN_WORDS:
                size = remaining - MIN_WORDS
            end = pos + size
        windows.append(tokens[pos:end])
        pos = end
    return windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(RAW_DATASET_PATH))
    parser.add_argument("--out", default=str(DATASET_PATH))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = pd.read_csv(args.raw)
    nlp = load_ner()
    print(f"Normalizing {len(df)} calls")
    df["clean"] = normalize_texts(df["text"].astype(str).tolist(), nlp)

    rng = np.random.default_rng(args.seed)
    rows, dropped = [], 0
    for row in df.itertuples():
        windows = cut_windows(row.clean.split(), rng)
        if not windows:
            dropped += 1
            continue
        keep = min(WINDOWS_PER_CALL[row.label], len(windows))
        chosen = sorted(rng.choice(len(windows), size=keep, replace=False))
        for i in chosen:
            rows.append((" ".join(windows[i]), row.label, row.scam_type, row.source, row.group))

    out = pd.DataFrame(rows, columns=COLUMNS + ["group"])
    out.to_csv(args.out, index=False)
    out["words"] = out["text"].str.split().str.len()
    print(f"Dropped {dropped} calls shorter than {MIN_WORDS} words")
    print(f"Wrote {len(out)} windows from {out['group'].nunique()} calls to {args.out}")
    print(out.groupby(["label", "source"]).agg(windows=("text", "size"), calls=("group", "nunique"), mean_words=("words", "mean")).round(1).to_string())


if __name__ == "__main__":
    main()
