import json

from common import LABELS, RESULTS_DIR

RUN_ORDER = ["random", "holdout", "source"]


def load_runs():
    runs = {}
    for path in RESULTS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf8"))
        if "per_class" in data and "split" in data:
            runs[path.stem] = data
    return runs


def sort_key(item):
    name, data = item
    return (data["model"] != "tfidf_logreg", RUN_ORDER.index(data["split"]), name)


def describe_run(name, data):
    lines = [f"### {name}", ""]
    holdout = f", held out {data['holdout']}" if data.get("holdout") else ""
    lines.append(f"Model {data['model']}, split {data['split']}{holdout}. Train windows {data['n_train']}, test windows {data['n_test']}.")
    lines.append(f"Accuracy {data['accuracy']:.3f}. Macro F1 over all three labels {data['macro_f1']:.3f}.")
    lines.append("")
    for label in LABELS:
        c = data["per_class"][label]
        note = "  (no test examples)" if c["support"] == 0 else ""
        lines.append(f"- {label}: precision {c['precision']:.2f}, recall {c['recall']:.2f}, F1 {c['f1']:.2f}, support {c['support']}{note}")
    lines += ["", "Confusion matrix, rows are true labels and columns are predicted labels:", "", "```"]
    lines.append(" " * 12 + "".join(f"{name:>12}" for name in LABELS))
    for label, row in zip(LABELS, data["confusion_matrix"]):
        lines.append(f"{label:12}" + "".join(f"{v:>12}" for v in row))
    lines += ["```", ""]
    return lines


def describe_leakage():
    path = RESULTS_DIR / "leakage_check.json"
    if not path.exists():
        return []
    report = json.loads(path.read_text(encoding="utf8"))
    lines = ["## Source leakage check", "", "A classifier is trained to guess the source of a window from its text alone, with windows of one call kept together. Chance level is the macro F1 expected from guessing.", ""]
    for key, block in report.items():
        if not isinstance(block, dict) or "results" not in block:
            continue
        r = block["results"]
        lines.append(
            f"- {key.replace('_', ' ')}: {len(block['sources'])} sources, chance about {block['chance_macro_f1']:.2f}. "
            f"Macro F1 with full text {r['full_text']['macro_f1']:.2f}, style only {r['style_only']['macro_f1']:.2f}, length only {r['length_only']['macro_f1']:.2f}."
        )
        for flag in block["flags"]:
            lines.append(f"  FLAG: {flag}")
    lines.append("")
    return lines


def describe_paraphrase():
    lines = []
    for path in sorted(RESULTS_DIR.glob("paraphrase_robustness_*.json")):
        d = json.loads(path.read_text(encoding="utf8"))
        lines += [
            f"- {d['model']}: accuracy on {d['n']} AI scam windows went from {d['original_accuracy']:.3f} to {d['paraphrased_accuracy']:.3f} "
            f"after paraphrasing. Predictions before {d['original_predictions']}, after {d['paraphrased_predictions']}."
        ]
    return ["## Paraphrase robustness", ""] + lines + [""] if lines else []


def main():
    runs = load_runs()
    lines = ["# Results summary", ""]
    lines += ["## Evaluation runs", ""]
    for name, data in sorted(runs.items(), key=sort_key):
        lines += describe_run(name, data)
    lines += describe_leakage()
    lines += describe_paraphrase()
    out = RESULTS_DIR / "summary.md"
    out.write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {out} with {len(runs)} runs")


if __name__ == "__main__":
    main()
