"""Fine-tune DistilBERT to find unhappy reviews, on the same split as the baseline.

15% of the training reviews are held back for validation. They decide which epoch to
keep and where to put the cut-off. The test reviews are scored once, with that choice.

Usage: python train_distilbert.py --out ../models/distilbert
       (add --model <folder> to use a downloaded copy of distilbert-base-uncased)
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DATA = Path(__file__).resolve().parent.parent / "data"
SEED, BATCH, EPOCHS, LEARNING_RATE, MAX_TOKENS = 42, 32, 3, 3e-5, 192

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="distilbert/distilbert-base-uncased")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv(DATA / "reviews_clean.csv", index_col="source_row")
df["unhappy"] = 1 - df["recommended"]
split = pd.read_csv(DATA / "split.csv", index_col="source_row")["split"].reindex(df.index)
test = df[split == "test"]
fit, valid = train_test_split(df[split == "train"], test_size=0.15, stratify=df.loc[split == "train", "unhappy"], random_state=SEED)

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)


def batches(frame, shuffle):
    """Group reviews of similar length, so little time is spent on padding."""
    order = np.random.permutation(len(frame)) if shuffle else np.arange(len(frame))
    lengths = frame["text"].str.len().to_numpy()
    window = BATCH * 50 if shuffle else len(frame)
    order = np.concatenate([w[np.argsort(lengths[w], kind="stable")] for w in np.split(order, range(window, len(order), window))])
    groups = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    if shuffle:
        random.shuffle(groups)
    return groups


def forward(frame, rows):
    tokens = tokenizer(frame["text"].iloc[rows].tolist(), padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
    with torch.autocast(device, dtype=torch.bfloat16):
        return model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]).logits.float()


def score(frame):
    model.eval()
    result = np.empty(len(frame))
    with torch.inference_mode():
        for rows in batches(frame, shuffle=False):
            result[rows] = forward(frame, rows).softmax(-1)[:, 1].cpu().numpy()
    return result


decay = [p for n, p in model.named_parameters() if p.ndim > 1]
no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=LEARNING_RATE)
total = EPOCHS * len(batches(fit, shuffle=False))
schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)

target = torch.tensor(fit["unhappy"].to_numpy())
history, best = [], -1.0
start = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []
    for step, rows in enumerate(batches(fit, shuffle=True), 1):
        loss = torch.nn.functional.cross_entropy(forward(fit, rows), target[rows].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); schedule.step(); optimizer.zero_grad()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"epoch {epoch} step {step}/{total // EPOCHS} loss {np.mean(losses[-50:]):.3f} {time.time() - start:.0f}s", flush=True)
    valid_scores = score(valid)
    precision = average_precision_score(valid["unhappy"], valid_scores)
    history.append({"epoch": epoch, "training loss": float(np.mean(losses)), "validation average precision": float(precision)})
    print(history[-1], flush=True)
    if precision > best:
        best, best_valid = precision, valid_scores
        model.save_pretrained(args.out); tokenizer.save_pretrained(args.out)

p, r, cutoffs = precision_recall_curve(valid["unhappy"], best_valid)
cutoff = float(cutoffs[(2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-9)).argmax()])

model = AutoModelForSequenceClassification.from_pretrained(args.out).to(device)     # the best epoch
test_scores = score(test)
pd.DataFrame({"unhappy": test["unhappy"], "score": test_scores, "flagged": (test_scores >= cutoff).astype(int)}).to_csv(DATA / "distilbert_test_predictions.csv")
pd.DataFrame({"unhappy": valid["unhappy"], "score": best_valid}).to_csv(DATA / "distilbert_validation_predictions.csv")
(args.out / "training.json").write_text(json.dumps({"cutoff": cutoff, "history": history, "minutes": (time.time() - start) / 60, "device": device}, indent=2))
print("done, cut-off", cutoff, flush=True)
