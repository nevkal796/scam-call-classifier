import argparse
import os
import subprocess
import sys

from common import DATA_DIR, MODELS_DIR

HOLDOUT_TYPES = ["tech_support", "prize_lottery", "bank_fraud"]
HOLDOUT_SOURCES = ["bothbosu_agents", "llm_generated", "youtube_scam_calls", "youtube_conversations", "aixblock_inbound"]


def run(*args):
    print(f"\n>>> {' '.join(args)}", flush=True)
    result = subprocess.run([sys.executable, "-W", "ignore", *args])
    if result.returncode != 0:
        raise SystemExit(f"Step failed with exit code {result.returncode}: {' '.join(args)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with_transformer", action="store_true")
    args = parser.parse_args()

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not (DATA_DIR / "ai_scam.csv").exists() or not (DATA_DIR / "legit.csv").exists():
        raise SystemExit("Build the base data first with the scripts in the data folder.")
    if has_key and not (DATA_DIR / "ai_legit.csv").exists():
        run("-m", "data.generate_ai_legit")

    run("-m", "data.build_dataset")
    run("-m", "data.normalize")
    run("-m", "data.check_leakage")

    run("train_baseline.py", "--split", "random")
    for t in HOLDOUT_TYPES:
        run("train_baseline.py", "--split", "holdout", "--holdout_type", t)
    for s in HOLDOUT_SOURCES:
        run("train_baseline.py", "--split", "source", "--holdout_source", s)
    MODELS_DIR.mkdir(exist_ok=True)
    run("train_baseline.py", "--split", "full", "--save_model", str(MODELS_DIR / "baseline.joblib"))

    if args.with_transformer:
        run("train_transformer.py", "--split", "random", "--save_model", str(MODELS_DIR / "transformer_random"))
        run("train_transformer.py", "--split", "holdout", "--holdout_type", HOLDOUT_TYPES[0])

    if has_key:
        run("paraphrase_test.py", "--model", "baseline")
        if args.with_transformer:
            run("paraphrase_test.py", "--model", "transformer")
    else:
        print("\nANTHROPIC_API_KEY is not set, so legit generation and the paraphrase test were skipped.")

    run("analyze_errors.py")
    run("summarize_results.py")


if __name__ == "__main__":
    main()
