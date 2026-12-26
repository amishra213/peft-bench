#!/usr/bin/env python3
"""Separate what fine-tuning changed into direction and magnitude, and test each alone.

    python demo.py            # first, to train the versions
    python decompose.py       # writes docs/decomposition.csv

Each row w of a weight matrix feeds one output unit. After fine-tuning it is w'.
  rotation   = angle between w and w', in degrees
  rescaling  = | ||w'|| / ||w|| - 1 |, in percent
Two counterfactual models are then built and tested:
  direction only = ||w||  * w' / ||w'||      magnitude only = ||w'|| * w / ||w||
Works for every method, DoRA included, because it compares merged weights.
"""
import csv
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from track_versions import run_tests

HERE = Path(__file__).resolve().parent
ORDER = ["lora", "rslora", "loraplus", "dora"]


def split(old, new):
    """Rotation, rescaling and the two counterfactual matrices, row by row."""
    n0, n1 = old.norm(dim=1, keepdim=True), new.norm(dim=1, keepdim=True)
    n0, n1 = n0.clamp_min(1e-12), n1.clamp_min(1e-12)
    cos = ((old * new).sum(1, keepdim=True) / (n0 * n1)).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cos)).flatten(), 100 * (n1 / n0 - 1).abs().flatten(), new * n0 / n1, old * n1 / n0


def percent(results, tests, general):
    hit = [r["passed"] for r, t in zip(results, tests) if (t["category"] == "general") == general]
    return 100 * sum(hit) / len(hit)


def main():
    demo = HERE / "demo"
    tests = [json.loads(x) for x in (demo / "tests.jsonl").read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(demo / "base")
    load = lambda: AutoModelForCausalLM.from_pretrained(demo / "base", dtype=torch.float32).eval()
    base = load().state_dict()
    runs = sorted((demo / "results" / "runs").iterdir(),
                  key=lambda p: (ORDER.index(p.name.split("-")[0]), int(p.name.split("-")[1][1:])))
    rows = []
    for run in runs:
        method, rank, _ = run.name.split("-")
        last = max(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        tuned = PeftModel.from_pretrained(load(), last).merge_and_unload().state_dict()
        turn, scale, only_dir, only_mag = [], [], dict(base), dict(base)
        for k, w in base.items():
            if w.ndim == 2 and not torch.equal(w, tuned[k]):
                a, m, only_dir[k], only_mag[k] = split(w, tuned[k])
                turn.append(a)
                scale.append(m)
        row = {"method": method.replace("plus", "+"), "rank": int(rank[1:]),
               "rotation_degrees": round(float(torch.cat(turn).median()), 1),
               "rescaling_percent": round(float(torch.cat(scale).median()), 1)}
        for name, weights in (("full", tuned), ("direction_only", only_dir), ("magnitude_only", only_mag)):
            model = load()
            model.load_state_dict(weights)
            result = run_tests(model, tok, tests, 5)
            row[f"{name}_task"] = round(percent(result, tests, False), 1)
            row[f"{name}_general"] = round(percent(result, tests, True), 1)
        rows.append(row)
        print(row, flush=True)
    with open(HERE / "docs" / "decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
