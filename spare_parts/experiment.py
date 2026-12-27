#!/usr/bin/env python3
"""Validation on spare parts logistics decisions. Runs on a CPU.

    python spare_parts/experiment.py prepare    # data and base model
    python spare_parts/experiment.py rates      # choose a learning rate for each method
    python spare_parts/experiment.py run        # the full comparison, through tune.py
    python spare_parts/analyse.py               # cost of decisions, baselines, figures

The base model is trained from scratch on number comparisons (its general ability)
and sees spare parts records only with random answers, so it knows the format but
not the decisions.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import scenarios as sc  # noqa: E402

OUT = HERE / "work"
METHODS, RANKS, SEEDS = ["lora", "rslora", "lora+", "dora"], [2, 8, 32], [0, 1, 2]
GRID = [3e-4, 1e-3, 3e-3, 1e-2]
TRAINING = {"epochs": 20, "batch": 32}
WORKERS = max(1, os.cpu_count() or 1)  # one training process per core


def general_questions():
    """Which of two numbers is larger or smaller? Every ordered pair, split once."""
    rows = [(f"{w} {a} {b}", str(max(a, b) if w == "larger" else min(a, b)))
            for w in ("larger", "smaller") for a in sc.NUMBERS for b in sc.NUMBERS if a != b]
    random.Random(5).shuffle(rows)
    return rows[300:], rows[:300]


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    names = sorted({k for _, g in sc.SCENARIOS.values() for k in g} | set(sc.SCENARIOS))
    answers = sorted({a for n in sc.SCENARIOS for a in sc.labels(n)} - set(names))
    words = ["<pad>", "<eos>", "<user>", "<bot>", "<unk>", "larger", "smaller"] + names + answers + [str(n) for n in sc.NUMBERS]
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(dict.fromkeys(words))}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = ("{% for m in messages %}{{ '<user> ' if m.role=='user' else '<bot> ' }}{{ m.content }} "
                         "{% endfor %}{% if add_generation_prompt %}<bot> {% endif %}")
    return tok


def base_model(tok, steps=5000):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    rng = random.Random(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=128, intermediate_size=384, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=4, pad_token_id=0, eos_token_id=1, bos_token_id=None))
    known, _ = general_questions()
    names, options = list(sc.SCENARIOS), {n: sc.labels(n) for n in sc.SCENARIOS}

    def random_record():
        n = rng.choice(names)
        text = " ".join([n] + [f"{k} {rng.choice(v)}" for k, v in sc.SCENARIOS[n][1].items()])
        return text, rng.choice(options[n])

    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 100) * .5 * (1 + math.cos(math.pi * s / steps)))
    for step in range(steps):
        rows = [rng.choice(known) if rng.random() < .7 else random_record() for _ in range(64)]
        prompts = [tok(f"<user> {q} <bot>", add_special_tokens=False)["input_ids"] for q, _ in rows]
        ends = [tok(f"{a} <eos>", add_special_tokens=False)["input_ids"] for _, a in rows]
        width = max(len(p) + len(e) for p, e in zip(prompts, ends))
        x = torch.tensor([p + e + [0] * (width - len(p) - len(e)) for p, e in zip(prompts, ends)])
        y = torch.tensor([[-100] * len(p) + e + [-100] * (width - len(p) - len(e)) for p, e in zip(prompts, ends)])
        loss = model(input_ids=x, attention_mask=(x != 0).long(), labels=y).loss
        loss.backward()
        opt.step()
        plan.step()
        opt.zero_grad()
        if step % 1000 == 0:
            print(step, round(loss.item(), 3), flush=True)
    return model


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def prepare():
    OUT.mkdir(exist_ok=True)
    tok = tokenizer()
    model = base_model(tok)
    model.save_pretrained(OUT / "base")
    tok.save_pretrained(OUT / "base")
    train, test = sc.split(600, 150)
    known, unseen = general_questions()
    ask = lambda q: [{"role": "user", "content": q}]
    rows = [{"messages": ask(x["text"]) + [{"role": "assistant", "content": x["best"]}]} for x in train]
    rows += [{"messages": ask(q) + [{"role": "assistant", "content": a}]} for q, a in known[:200]]  # a small reminder
    write(OUT / "train.jsonl", rows)
    write(OUT / "tests.jsonl", [{"category": x["scenario"], "messages": ask(x["text"]), "answer": x["best"],
                                 "must_include": [x["best"]]} for x in test]
          + [{"category": "general", "messages": ask(q), "answer": a, "must_include": [a]} for q, a in unseen])
    print(f"{len(rows)} training records, {len(test)} spare parts tests, {len(unseen)} general tests, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")


def rates():
    """Lowest loss on held-back training records at rank 8. Test records are not used."""
    os.environ["OMP_NUM_THREADS"] = "1"

    def one(job):
        method, lr = job
        out = OUT / "rates" / f"{method}-{lr:g}"
        if not list(out.glob("checkpoint-*")):
            subprocess.run([sys.executable, str(HERE.parent / "train_lora.py"), "--model", str(OUT / "base"), "--data",
                            str(OUT / "train.jsonl"), "--out", str(out), "--rank", "8", "--method", method,
                            "--lr", str(lr), "--epochs", str(TRAINING["epochs"]), "--batch", str(TRAINING["batch"]),
                            "--accumulate", "1", "--versions", "1", "--seed", "99"], check=True, capture_output=True)
        state = json.loads((max(out.glob("checkpoint-*")) / "trainer_state.json").read_text())
        loss = [h["eval_loss"] for h in state["log_history"] if "eval_loss" in h][-1]
        print(method, lr, round(loss, 4), flush=True)
        return method, lr, loss

    jobs = [(m, lr) for m in METHODS for lr in (GRID if m != "lora+" else [x / 10 for x in GRID])]
    found = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for method, lr, loss in pool.map(one, jobs):
            found.setdefault(method, {})[lr] = loss
    best = {m: min(v, key=v.get) for m, v in found.items()}
    (OUT / "rates.json").write_text(json.dumps({"loss": found, "best": best}, indent=1))
    print(best)


def run():
    best = json.loads((OUT / "rates.json").read_text())["best"]
    (OUT / "config.yaml").write_text(json.dumps({  # JSON is valid YAML
        "model": "base", "train_data": "train.jsonl", "tests": "tests.jsonl", "out": "results",
        "sweep": {"methods": METHODS, "ranks": RANKS, "seeds": SEEDS, "extend": 0},
        "training": {**TRAINING, "accumulate": 1, "versions": 2, "lr": 1e-3, "lr_by_method": best},
        "testing": {"max_new": 3, "batch": 128, "leak_similarity": 1.01}, "judges": []}, indent=1))
    # Train in parallel first. tune.py then finds the finished runs and does the rest.
    import tune
    cfg, out = tune.load_config(OUT / "config.yaml"), OUT / "results"
    out.mkdir(exist_ok=True)
    data, _ = tune.drop_leaks(tune.read_jsonl(cfg["train_data"]), tune.read_jsonl(cfg["tests"]), 1.01)
    clean = out / "train_clean.jsonl"
    clean.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in data), encoding="utf-8")
    for folder in (out / "runs").glob("*"):
        if not (folder / "done.txt").exists():
            shutil.rmtree(folder)  # left over from an interrupted run
    os.environ["OMP_NUM_THREADS"] = "1"
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda j: tune.train(cfg, clean, *j, out),
                      [(m, r, s) for s in SEEDS for m in METHODS for r in RANKS]))
    os.environ["OMP_NUM_THREADS"] = str(WORKERS)
    sys.exit(subprocess.run([sys.executable, str(HERE.parent / "tune.py"), str(OUT / "config.yaml")]).returncode)


if __name__ == "__main__":
    {"prepare": prepare, "rates": rates, "run": run}[sys.argv[1]]()
