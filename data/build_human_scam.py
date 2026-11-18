import argparse
import json
import math
import re
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from common import COLUMNS, DATA_DIR, RAW_DIR

REPO = "sumitkant/scam-nonscam-youtube-calls"
ARCHIVE = "SCAM.tar.gz"
ARCHIVE_MB = 940
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}
SOURCE = "youtube_scam_calls"
UNKNOWN_TYPE = "unknown"
MIN_WORDS = 40
TARGET_RATE = 16000
SKIP_FOLDER = "downloads_originals"
SCAM_TYPE_KEYWORDS = [
    ("irsscam", "irs"),
    ("support", "tech_support"),
    ("bank", "bank_fraud"),
]


def download(target):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, ARCHIVE, repo_type="dataset", local_dir=str(target / "archive"))
    out = target / "audio"
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path) as tar:
        tar.extractall(out, filter="data")
    return out


def load_audio(path):
    if path.suffix.lower() != ".wav":
        return str(path)
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"Unsupported sample width in {path.name}")
        rate, channels = w.getframerate(), w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = raw.astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        divisor = math.gcd(rate, TARGET_RATE)
        audio = resample_poly(audio, TARGET_RATE // divisor, rate // divisor).astype(np.float32)
    return audio


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def infer_scam_type(name):
    lowered = name.lower()
    for keyword, scam_type in SCAM_TYPE_KEYWORDS:
        if keyword in lowered:
            return scam_type
    return UNKNOWN_TYPE


def find_audio(audio_dir):
    groups = {}
    for p in audio_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        rel = p.relative_to(audio_dir)
        if p.name.startswith("._") or "__MACOSX" in rel.parts or SKIP_FOLDER in rel.parts:
            continue
        groups.setdefault(p.parent, []).append(p)
    return {g: sorted(ps, key=natural_key) for g, ps in groups.items()}


def transcribe(audio_dir, cache, model_size):
    from faster_whisper import WhisperModel

    done = {}
    if cache.exists():
        with open(cache, encoding="utf8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["file"]] = rec
    groups = find_audio(audio_dir)
    files = [p for ps in groups.values() for p in ps]
    todo = [p for p in files if str(p.relative_to(audio_dir)) not in done]
    print(f"{len(groups)} calls and {len(files)} audio segments found, {len(todo)} segments still to transcribe")

    if todo:
        model = WhisperModel(model_size, device="auto", compute_type="int8")
        with open(cache, "a", encoding="utf8") as sink:
            for i, p in enumerate(todo, 1):
                segments, info = model.transcribe(load_audio(p), language="en", vad_filter=True)
                text = " ".join(s.text.strip() for s in segments).strip()
                rec = {"file": str(p.relative_to(audio_dir)), "text": text, "duration": info.duration}
                sink.write(json.dumps(rec) + "\n")
                sink.flush()
                done[rec["file"]] = rec
                print(f"{i}/{len(todo)} transcribed")

    calls = []
    for group, ps in groups.items():
        parts = [done[str(p.relative_to(audio_dir))]["text"] for p in ps]
        calls.append({"group": group.name, "text": " ".join(x for x in parts if x)})
    return calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--confirm_large_download", action="store_true")
    parser.add_argument("--model_size", default="small")
    parser.add_argument("--out", default=str(DATA_DIR / "human_scam.csv"))
    args = parser.parse_args()

    target = RAW_DIR / "youtube_scam"
    if args.download:
        if not args.confirm_large_download:
            print(f"The archive is about {ARCHIVE_MB} MB. Add confirm_large_download to proceed.")
            sys.exit(1)
        audio_dir = download(target)
    elif args.audio_dir:
        audio_dir = Path(args.audio_dir)
    else:
        print("No audio source given. Pass audio_dir with a folder of scam call recordings, or download with confirmation.")
        sys.exit(1)

    target.mkdir(parents=True, exist_ok=True)
    records = transcribe(audio_dir, target / "transcripts.jsonl", args.model_size)
    rows = [
        (r["text"], "human_scam", infer_scam_type(r["group"]), SOURCE, r["group"])
        for r in records
        if len(r["text"].split()) >= MIN_WORDS
    ]
    df = pd.DataFrame(rows, columns=COLUMNS + ["group"])
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} human_scam rows to {args.out}")


if __name__ == "__main__":
    main()
