import argparse
import itertools
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from common import COLUMNS, DATA_DIR, NO_SCAM_TYPE, SEED
from data.generate_ai_scam import (
    DEFAULT_MODEL,
    KEY_VAR,
    LENGTHS,
    OPENINGS,
    OUTCOMES,
    RECIPIENTS,
    TONES,
    generate,
    load_done,
)

TOPICS = {
    "tax": "a caller from a tax preparation office or a tax authority representative returning a scheduled call about a missing document or an appointment, who never demands immediate payment or threatens anyone",
    "tech_support": "a caller from a company help desk following up on a support ticket the recipient opened earlier, who never asks for remote access or payment up front",
    "bank": "a caller from the recipient's bank confirming a recent transaction or card activity, who never asks for a full card number, PIN or one time code",
    "family_friend": "a friend or relative calling to catch up, make plans or ask for a small ordinary favor",
    "package_delivery": "a delivery driver or courier calling to arrange a delivery window or ask where to leave a package, who never asks for a fee or card details",
    "prize_lottery": "a caller from a local library, school or charity confirming that the recipient won a small raffle prize that can be picked up for free",
    "utility": "a caller from the electric, gas or water utility confirming a service appointment or discussing a billing question and offering a payment plan, with no threats",
}
SENSITIVITY = {
    "routine": "The call is ordinary and low stakes.",
    "sensitive": "The call involves money, accounts or personal details, handled in a completely legitimate way.",
    "urgent": "The call is time sensitive and the caller sounds busy or pressed for time, but everything about it is legitimate.",
}


def build_jobs(n, seed):
    rng = random.Random(seed)
    grid = list(itertools.product(TOPICS, TONES, SENSITIVITY, LENGTHS))
    jobs = []
    while len(jobs) < n:
        rng.shuffle(grid)
        jobs += grid
    out = []
    for i, (topic, tone, sensitivity, length) in enumerate(jobs[:n]):
        lo, hi = LENGTHS[length]
        out.append(
            {
                "id": i,
                "scam_type": NO_SCAM_TYPE,
                "topic": topic,
                "tone": tone,
                "subtlety": sensitivity,
                "length": length,
                "turns": rng.randint(lo, hi),
                "recipient": rng.choice(RECIPIENTS),
                "opening": rng.choice(OPENINGS),
                "outcome": rng.choice(OUTCOMES),
            }
        )
    return out


def build_prompt(job):
    return (
        "Write a realistic phone call transcript for a research dataset used to train scam detection software. "
        "This call is completely legitimate and is not a scam.\n"
        f"Scenario: {TOPICS[job['topic']]}.\n"
        f"Caller tone: {TONES[job['tone']]}.\n"
        f"{SENSITIVITY[job['subtlety']]}\n"
        f"The recipient is {job['recipient']}.\n"
        f"{job['opening']} {job['outcome']}\n"
        f"Use about {job['turns']} turns in total. Write natural spoken language with hesitations, interruptions "
        "and short replies where fitting. Invent names and details freely.\n"
        "Format every turn on its own line starting with either Caller: or Recipient:\n"
        "Output only the transcript, with no title, notes or explanation."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=360)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jsonl", default=str(DATA_DIR / "ai_legit.jsonl"))
    parser.add_argument("--out", default=str(DATA_DIR / "ai_legit.csv"))
    args = parser.parse_args()

    if not os.environ.get(KEY_VAR):
        print(f"{KEY_VAR} is not set. Nothing was generated. Set the variable and run this script again.")
        sys.exit(1)

    import anthropic

    client = anthropic.Anthropic(max_retries=5)
    done = load_done(args.jsonl)
    jobs = [j for j in build_jobs(args.n, args.seed) if j["id"] not in done]
    print(f"{len(done)} already generated, {len(jobs)} to go")

    with open(args.jsonl, "a", encoding="utf8") as sink, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(generate, client, args.model, j, build_prompt): j for j in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                text = fut.result()
            except Exception as exc:
                print(f"Job {job['id']} failed: {type(exc).__name__}: {exc}")
                continue
            if text is None:
                print(f"Job {job['id']} returned an unusable transcript")
                continue
            rec = dict(job, text=text, model=args.model)
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            done[job["id"]] = rec
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} requests finished")

    rows = [
        (r["text"], "legit", NO_SCAM_TYPE, "llm_generated", r["tone"], r["subtlety"], r["length"], r["topic"])
        for r in done.values()
    ]
    df = pd.DataFrame(rows, columns=COLUMNS + ["tone", "subtlety", "length", "topic"])
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} legit rows to {args.out}")


if __name__ == "__main__":
    main()
