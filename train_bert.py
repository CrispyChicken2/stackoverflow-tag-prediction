"""Deep learning model: bert-base-uncased fine-tuned to predict the primary tag of a post from its title.

The number of epochs is chosen on the validation set (best validation macro-F1 is kept);
the test set is scored once, by the kept checkpoint.
"""

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
# Recent transformers versions fetch optional speed-up kernels from the Hugging Face Hub on model.train();
# that network call can be rate-limited and crash training, so it is turned off.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import ROOT, load_splits
from metrics import evaluate

BASE_MODEL = "bert-base-uncased"
MODEL_DIR = ROOT / "models" / "stackoverflow_bert_Oscar_Hunaut"
RESULTS_PATH = ROOT / "results" / "bert_results.json"
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 10
LR = 5e-5
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(tokenizer, titles, labels=None, shuffle=False):
    items = list(range(len(titles)))

    def collate(idx):
        enc = tokenizer([titles[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in idx])
        return enc

    return DataLoader(items, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_scores(model, tokenizer, titles, device):
    model.eval()
    out = []
    for batch in batches(tokenizer, list(titles)):
        logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out)


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test, classes = load_splits()
    label_of = {tag: i for i, tag in enumerate(classes)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id=label_of,
    ).to(device)

    loader = batches(tokenizer, list(train["title"]), [label_of[t] for t in train["tag"]], shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    history, best_f1 = [], -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch in loader:
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
        val_metrics = evaluate(val["tag"], predict_scores(model, tokenizer, val["title"], device), classes)
        history.append({"epoch": epoch, "train_loss": total / len(loader), **val_metrics})
        print(f"epoch {epoch}  loss {total / len(loader):.3f}  val macro-F1 {val_metrics['macro_f1']:.3f}  acc {val_metrics['accuracy']:.3f}")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

    best_epoch = max(history, key=lambda h: h["macro_f1"])["epoch"]
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    test_metrics = evaluate(test["tag"], predict_scores(model, tokenizer, test["title"], device), classes)
    print(f"kept epoch {best_epoch}; test:", {k: round(v, 3) for k, v in test_metrics.items()})

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(
        {"base_model": BASE_MODEL, "lr": LR, "batch_size": BATCH_SIZE, "max_len": MAX_LEN,
         "best_epoch": best_epoch, "history": history, "test": test_metrics}, indent=2))
    print(f"saved {MODEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
