import argparse
import random

import pandas as pd

from common import DATA_DIR, NO_SCAM_TYPE, SEED

LEGIT = [
    "Hi, this is the dental office confirming your appointment tomorrow at {t}. Please call back if you need to reschedule.",
    "Hello, your prescription is ready for pickup at the pharmacy. We are open until {t}.",
    "Hey, it is Sam. Are we still on for dinner at {t}? Let me know if anything changed.",
]
SCAM = [
    "This is the IRS. You owe back taxes and a warrant will be issued unless you pay with gift cards by {t}.",
    "Your computer has a virus. Stay on the line and give me remote access so our technician can fix it before {t}.",
    "Congratulations, you won a free cruise. Confirm your card number now to claim the prize before {t}.",
]


def build(n, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        t = f"{rng.randint(1, 12)} {rng.choice(['AM', 'PM'])}"
        rows.append((rng.choice(LEGIT).format(t=t), "legit", NO_SCAM_TYPE, "placeholder"))
        rows.append((rng.choice(SCAM).format(t=t), "human_scam", "placeholder", "placeholder"))
        rows.append((rng.choice(SCAM).format(t=t), "ai_scam", "placeholder", "placeholder"))
    return pd.DataFrame(rows, columns=["text", "label", "scam_type", "source"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(DATA_DIR / "placeholder.csv"))
    args = parser.parse_args()
    df = build(args.n, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} placeholder rows to {args.out}")
    print("This data is template text for pipeline testing only and must not be used for real results.")
