"""Extended evaluation: several samples per prompt, and every model scored on the same test sets.

Needs the Condition 2 weights saved by the notebook (./gpt2-email-final).
Condition 4 weights are downloaded from the HuggingFace Hub.

    python evaluate.py                      # full run, GPU recommended
    python evaluate.py --limit 100          # quick check

Writes results/samples.csv and results/test_loss.csv.
"""
import argparse
import csv
import math
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

SEP_TOKEN = "<|reply|>"
MAX_LEN = 512
PROMPTS = [
    "Hi, just wanted to follow up on the report from last week. Any update?",
    "Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal.",
    "Hey, are you free for lunch tomorrow? Let me know!",
]
BLOCKED = ["ferc", "enron", "mmbtu", "kwh", "megawatt", "refund", "invoice"]


def keep(x):
    """Same filter the notebook uses for Condition 4."""
    body = x["email_body"]
    return (100 < len(body) < 400 and len(x["subject_line"]) > 10
            and not any(w in body.lower() for w in BLOCKED))


def encode(tok, email, target=None):
    """Return (ids, n_prompt). Only the email is truncated, so separator and target always survive."""
    sep = tok(SEP_TOKEN, add_special_tokens=False)["input_ids"]
    tgt = [] if target is None else tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    room = MAX_LEN - len(sep) - len(tgt)
    body = tok(email, add_special_tokens=False, truncation=True, max_length=room)["input_ids"]
    return body + sep + tgt, len(body) + len(sep)


@torch.no_grad()
def target_loss(model, tok, rows, device):
    """Mean loss per token on the subject line only (the email is context, not scored)."""
    total, count = 0.0, 0
    for r in rows:
        ids, n = encode(tok, r["email_body"], r["subject_line"])
        x = torch.tensor([ids], device=device)
        logits = model(x).logits[0, n - 1:-1].float()
        total += torch.nn.functional.cross_entropy(logits, x[0, n:], reduction="sum").item()
        count += len(ids) - n
    return total / count


@torch.no_grad()
def sample(model, tok, prompt, n, penalty, device):
    ids, n_prompt = encode(tok, prompt)
    x = torch.tensor([ids], device=device)
    out = model.generate(
        input_ids=x, attention_mask=torch.ones_like(x), num_return_sequences=n,
        do_sample=True, temperature=0.75, top_k=50, max_new_tokens=80,
        repetition_penalty=penalty, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    return [tok.decode(o[n_prompt:], skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="gpt2")
    ap.add_argument("--c2", default="./gpt2-email-final")
    ap.add_argument("--c4", default="dbyers15/gpt2-email-reply")
    ap.add_argument("--data", default="Yale-LILY/aeslc")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="max test emails per set (0 = all)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    from datasets import load_dataset
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = load_dataset(a.data, split="test")
    sets = {"full test": list(test), "filtered test": [r for r in test if keep(r)]}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}

    # Temperature and length are fixed, so conditions differ only in weights and penalty.
    # "C4 weights, no penalty" completes a 2x2 of training data x repetition penalty.
    models = [
        ("base", a.base, [("C1 baseline", 1.0)]),
        ("full AESLC", a.c2, [("C2 full AESLC", 1.0), ("C3 full AESLC + penalty", 1.3)]),
        ("filtered AESLC", a.c4, [("C4 weights, no penalty", 1.0), ("C4 filtered + penalty", 1.3)]),
    ]
    sample_rows, loss_rows = [], []
    for name, path, conditions in models:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
        for set_name, rows in sets.items():
            loss = target_loss(model, tok, rows, device)
            loss_rows.append([name, set_name, len(rows), round(loss, 4), round(math.exp(loss), 2)])
            print(loss_rows[-1])
        for cond, penalty in conditions:
            for prompt in PROMPTS:
                set_seed(42)
                for i, text in enumerate(sample(model, tok, prompt, a.samples, penalty, device), 1):
                    sample_rows.append([cond, prompt, i, text])

    os.makedirs(a.out, exist_ok=True)
    for fname, header, rows in [
        ("samples.csv", ["condition", "prompt", "sample", "output"], sample_rows),
        ("test_loss.csv", ["trained_on", "test_set", "n_emails", "subject_line_loss", "perplexity"], loss_rows),
    ]:
        with open(os.path.join(a.out, fname), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header] + rows)
    print(f"Saved {len(sample_rows)} samples and {len(loss_rows)} scores to {a.out}/")


if __name__ == "__main__":
    main()
