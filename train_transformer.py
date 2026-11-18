import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (
    DATASET_PATH,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    RESULTS_DIR,
    SEED,
    evaluate,
    load_dataset,
    make_split,
    run_name,
    save_json,
)


def encode(tokenizer, texts, labels, max_len):
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    ids = torch.tensor([LABEL2ID[x] for x in labels])
    return [
        {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": ids[i]}
        for i in range(len(ids))
    ]


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            out.extend(model(**batch).logits.argmax(dim=-1).cpu().tolist())
    return [ID2LABEL[i] for i in out]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATASET_PATH))
    parser.add_argument("--split", choices=["random", "holdout", "source", "full"], default="random")
    parser.add_argument("--holdout_type", default=None)
    parser.add_argument("--holdout_source", default=None)
    parser.add_argument("--save_model", default=None)
    parser.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device {device}")

    df = load_dataset(args.data)
    train, test = make_split(df, args.split, args.holdout_type, args.holdout_source, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    train_loader = DataLoader(
        encode(tokenizer, train["text"], train["label"], args.max_len),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: {k: torch.stack([x[k] for x in b]) for k in b[0]},
    )
    test_loader = DataLoader(
        encode(tokenizer, test["text"], test["label"], args.max_len),
        batch_size=args.batch_size,
        collate_fn=lambda b: {k: torch.stack([x[k] for x in b]) for k in b[0]},
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
        print(f"Epoch {epoch + 1}: mean loss {total / len(train_loader):.4f}")

    if args.save_model:
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)
        print(f"Saved model trained on {len(train)} windows to {args.save_model}")
    if len(test) == 0:
        return

    preds = predict(model, test_loader, device)
    holdout = args.holdout_type or args.holdout_source
    name = run_name("transformer", args.split, holdout)
    result = evaluate(test["label"], preds)
    result.update(
        {
            "model": args.model_name,
            "split": args.split,
            "holdout": holdout,
            "n_train": len(train),
            "n_test": len(test),
            "device": device,
        }
    )
    save_json(result, RESULTS_DIR / f"{name}.json")
    test.assign(pred=preds).to_csv(RESULTS_DIR / f"predictions_{name}.csv", index=False)
    print(f"{name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
