import argparse
import sys
from pathlib import Path

from classifier import load_classifier
from common import LABELS, MODELS_DIR
from data.normalize import load_ner, normalize_texts

DESCRIPTIONS = {
    "legit": "a normal call",
    "human_scam": "a scam run by a real person",
    "ai_scam": "a scam that reads like an AI generated script",
}


def classify(classifier, nlp, text):
    cleaned = normalize_texts([text], nlp)[0]
    probs = classifier.predict_proba([cleaned])[0]
    return cleaned, dict(zip(LABELS, probs))


def report(cleaned, probs):
    words = len(cleaned.split())
    best = max(probs, key=probs.get)
    print(f"\nWords after cleaning: {words}")
    if words < 40:
        print("Warning: very short text, the verdict will be unreliable. Paste at least 100 words.")
    print(f"Verdict: {best} ({DESCRIPTIONS[best]}), confidence {probs[best]:.0%}")
    for label in LABELS:
        print(f"  {label:12} {probs[label]:6.1%}  " + "#" * int(probs[label] * 30))
    print(f"  Scam probability (human plus AI): {probs['human_scam'] + probs['ai_scam']:.1%}")


def read_pasted():
    print("Paste the call text, then press Enter on an empty line. Type quit to exit.")
    lines = []
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        if not lines and line.strip().lower() in {"quit", "exit"}:
            return None
        if not line.strip():
            if lines:
                break
            continue
        lines.append(line.strip())
    return " ".join(lines) if lines else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=None)
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--model_path", default=None)
    args = parser.parse_args()

    default = MODELS_DIR / ("baseline.joblib" if args.model == "baseline" else "transformer_random")
    model_path = Path(args.model_path) if args.model_path else default
    if not model_path.exists():
        raise SystemExit(f"No trained model at {model_path}. Follow the Build a model step in README.md first.")
    classifier = load_classifier(args.model, str(model_path))
    nlp = load_ner()

    if args.file:
        text = open(args.file, encoding="utf8").read()
        report(*classify(classifier, nlp, text))
        return

    while True:
        text = read_pasted()
        if text is None:
            break
        report(*classify(classifier, nlp, text))
        print()


if __name__ == "__main__":
    main()
