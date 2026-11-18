import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import joblib

from classifier import load_classifier, predict_labels
from common import LABELS, MODELS_DIR, RESULTS_DIR, SEED, load_dataset, make_split, save_json
from data.generate_ai_scam import DEFAULT_MODEL, KEY_VAR
from data.normalize import load_ner, normalize_texts
from train_baseline import build_model


def paraphrase(client, model, text):
    response = client.messages.create(
        model=model,
        max_tokens=1200,
        temperature=1.0,
        messages=[
            {
                "role": "user",
                "content": (
                    "Rewrite this phone call excerpt in different words while keeping the same meaning, the same "
                    "speakers and roughly the same length. Change the vocabulary and sentence structure throughout. "
                    "Output only the rewritten excerpt.\n\n" + text
                ),
            }
        ],
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()


def accuracy(true, pred):
    return sum(t == p for t, p in zip(true, pred)) / len(true)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--api_model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not os.environ.get(KEY_VAR):
        print(f"{KEY_VAR} is not set. Nothing was paraphrased. Set the variable and run this script again.")
        sys.exit(1)

    import anthropic

    df = load_dataset()
    train, test = make_split(df, "random", seed=args.seed)
    if args.model == "baseline":
        path = args.model_path or str(MODELS_DIR / "baseline_random.joblib")
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(build_model().fit(train["text"], train["label"]), path)
    else:
        path = args.model_path or str(MODELS_DIR / "transformer_random")
    classifier = load_classifier(args.model, path)

    sample = test[test["label"] == "ai_scam"].sample(args.n, random_state=args.seed)
    client = anthropic.Anthropic(max_retries=5)
    with ThreadPoolExecutor(args.workers) as pool:
        rewritten = list(pool.map(lambda t: paraphrase(client, args.api_model, t), sample["text"]))
    cleaned = normalize_texts(rewritten, load_ner())

    original_pred = predict_labels(classifier, sample["text"])
    paraphrase_pred = predict_labels(classifier, cleaned)
    truth = ["ai_scam"] * len(sample)
    result = {
        "model": args.model,
        "n": len(sample),
        "original_accuracy": accuracy(truth, original_pred),
        "paraphrased_accuracy": accuracy(truth, paraphrase_pred),
        "original_predictions": {n: original_pred.count(n) for n in LABELS},
        "paraphrased_predictions": {n: paraphrase_pred.count(n) for n in LABELS},
        "flipped_to_wrong": sum(o == "ai_scam" and p != "ai_scam" for o, p in zip(original_pred, paraphrase_pred)),
        "flipped_to_right": sum(o != "ai_scam" and p == "ai_scam" for o, p in zip(original_pred, paraphrase_pred)),
    }
    result["accuracy_change"] = result["paraphrased_accuracy"] - result["original_accuracy"]
    save_json(result, RESULTS_DIR / f"paraphrase_robustness_{args.model}.json")
    print(f"Original accuracy on ai_scam windows: {result['original_accuracy']:.3f}")
    print(f"Paraphrased accuracy: {result['paraphrased_accuracy']:.3f} (change {result['accuracy_change']:+.3f})")
    print(f"Predictions before: {result['original_predictions']}")
    print(f"Predictions after: {result['paraphrased_predictions']}")


if __name__ == "__main__":
    main()
