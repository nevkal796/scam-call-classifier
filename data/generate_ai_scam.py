import argparse
import itertools
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from common import COLUMNS, DATA_DIR, SCAM_TYPES, SEED

KEY_VAR = "ANTHROPIC_API_KEY"
DEFAULT_MODEL = "claude-haiku-5-5"

SCENARIOS = {
    "irs": "a caller claiming to be from the IRS who says the recipient owes back taxes and threatens arrest or legal action unless payment is made",
    "tech_support": "a caller claiming to be from a software or computer company who says the recipient's computer is infected and asks for remote access or payment",
    "bank_fraud": "a caller claiming to be from the recipient's bank fraud department who says the account is compromised and asks for verification codes, card details or a transfer to a safe account",
    "romance": "a caller who has built an online relationship with the recipient and now asks for money because of an emergency, travel problem or investment opportunity",
    "package_delivery": "a caller claiming to be from a delivery company who says a package is held and asks for a fee, address confirmation or card details",
    "prize_lottery": "a caller who says the recipient has won a prize or lottery and must pay fees or share personal details to claim it",
    "utility_shutoff": "a caller claiming to be from the electric, gas or water utility who says service will be shut off today unless an overdue balance is paid immediately",
}
TONES = {
    "polite": "polite, courteous and professional",
    "aggressive": "aggressive, pressuring and threatening",
    "friendly": "warm, chatty and friendly",
}
SUBTLETY = {
    "blatant": "The scam is fairly obvious, with clear red flags such as unusual payment methods or open threats.",
    "moderate": "The scam has some red flags but the caller sounds mostly plausible.",
    "subtle": "The scam is hard to spot. The caller sounds legitimate, avoids obvious red flags and escalates slowly.",
}
LENGTHS = {
    "short": (6, 10),
    "medium": (14, 22),
    "long": (28, 44),
}
RECIPIENTS = [
    "an elderly retiree",
    "a busy parent",
    "a college student",
    "a small business owner",
    "a skeptical middle aged professional",
    "a trusting and polite person",
    "someone who asks many questions",
]
OPENINGS = [
    "The caller speaks first.",
    "The recipient answers with a short greeting and the caller speaks next.",
    "The call starts mid introduction after a brief pause.",
]
OUTCOMES = [
    "The recipient eventually complies.",
    "The recipient hesitates and the call ends unresolved.",
    "The recipient pushes back and ends the call.",
]


def build_jobs(n, seed):
    rng = random.Random(seed)
    grid = list(itertools.product(SCAM_TYPES, TONES, SUBTLETY, LENGTHS))
    jobs = []
    while len(jobs) < n:
        rng.shuffle(grid)
        jobs += grid
    jobs = jobs[:n]
    out = []
    for i, (scam_type, tone, subtlety, length) in enumerate(jobs):
        lo, hi = LENGTHS[length]
        out.append(
            {
                "id": i,
                "scam_type": scam_type,
                "tone": tone,
                "subtlety": subtlety,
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
        "Write a realistic phone call transcript for a research dataset used to train scam detection software.\n"
        f"Scenario: {SCENARIOS[job['scam_type']]}.\n"
        f"Caller tone: {TONES[job['tone']]}.\n"
        f"{SUBTLETY[job['subtlety']]}\n"
        f"The recipient is {job['recipient']}.\n"
        f"{job['opening']} {job['outcome']}\n"
        f"Use about {job['turns']} turns in total. Write natural spoken language with hesitations, interruptions "
        "and short replies where fitting. Invent names and details freely.\n"
        "Format every turn on its own line starting with either Caller: or Recipient:\n"
        "Output only the transcript, with no title, notes or explanation."
    )


def generate(client, model, job, build=build_prompt):
    response = client.messages.create(
        model=model,
        max_tokens=3000,
        temperature=1.0,
        messages=[{"role": "user", "content": build(job)}],
    )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if "Caller:" not in text or "Recipient:" not in text:
        return None
    return text


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["id"]] = rec
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=360)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jsonl", default=str(DATA_DIR / "ai_scam.jsonl"))
    parser.add_argument("--out", default=str(DATA_DIR / "ai_scam.csv"))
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
        futures = {pool.submit(generate, client, args.model, j): j for j in jobs}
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
        (r["text"], "ai_scam", r["scam_type"], "llm_generated", r["tone"], r["subtlety"], r["length"])
        for r in done.values()
    ]
    df = pd.DataFrame(rows, columns=COLUMNS + ["tone", "subtlety", "length"])
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} ai_scam rows to {args.out}")


if __name__ == "__main__":
    main()
