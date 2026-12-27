#!/usr/bin/env python3
"""Reference: train every weight of the base model on the same data.

    python spare_parts/full.py
"""
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]


def fit(tok, rows, lr, seed, epochs=20, batch=32, held=None):
    from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup
    from train_lora import collate
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(HERE / "work" / "base", dtype=torch.float32)
    opt, make = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.0), collate(0)
    steps = epochs * -(-len(rows) // batch)
    plan, rng = get_linear_schedule_with_warmup(opt, steps // 20, steps), random.Random(seed)
    for _ in range(epochs):
        order = rows[:]
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            model(**make(order[i:i + batch])).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()
    model.eval()
    if held is None:
        return model
    with torch.no_grad():
        return float(model(**make(held)).loss)


def part(seed, rows):
    """Training and held-back records, split exactly as in train_lora.py."""
    random.Random(seed).shuffle(rows)
    n = max(1, len(rows) // 10)
    return rows[n:], rows[:n]


def main():
    from transformers import AutoTokenizer
    from track_versions import run_tests
    from train_lora import encode
    work = HERE / "work"
    tok = AutoTokenizer.from_pretrained(work / "base")
    read = lambda: [encode(tok, json.loads(x)["messages"], 2048) for x in (work / "train.jsonl").read_text().splitlines()]
    tests = [json.loads(x) for x in (work / "tests.jsonl").read_text().splitlines()]
    kept, held = part(99, read())
    loss = {}
    for lr in (1e-4, 3e-4, 1e-3):
        loss[lr] = fit(tok, kept, lr, 99, held=held)
        print(lr, round(loss[lr], 4), flush=True)
    best = min(loss, key=loss.get)
    out = {}
    for seed in (0, 1, 2):
        out[seed] = run_tests(fit(tok, part(seed, read())[0], best, seed), tok, tests, 3, 128)
        print("seed", seed, "done", flush=True)
    (work / "full.json").write_text(json.dumps({"loss": loss, "best": best, "answers": out}))


if __name__ == "__main__":
    main()
