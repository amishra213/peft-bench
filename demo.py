#!/usr/bin/env python3
"""Controlled experiment on a small synthetic model. Runs on a CPU, needs no downloads.

    pip install -r requirements.txt
    python demo.py

Builds a tiny language model that knows one skill (counting: after n4 comes n5),
then fine-tunes it on a new one (which zone stores which item) with four methods at
three sizes each. A good version learns the new skill AND still counts.

The data is synthetic. The experiment tests the procedure and does not predict how
the methods rank on full-size models.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo"
ZONES = ["bulk", "cold", "fast", "hazard"]
COUNT = [(f"after n{i}", f"n{i + 1}") for i in range(40)]
STORE = [(f"where store item{i}", ZONES[(i * 7 + i // 5) % 4]) for i in range(40)]


def tiny_model(folder):
    random.seed(0)
    torch.manual_seed(0)
    words = ["<pad>", "<eos>", "<user>", "<bot>", "<unk>", "after", "store", "where", "please", "now",
             "tell", "me"] + [f"item{i}" for i in range(40)] + ZONES + [f"n{i}" for i in range(41)]
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = ("{% for m in messages %}{{ '<user> ' if m.role=='user' else '<bot> ' }}{{ m.content }} "
                         "{% endfor %}{% if add_generation_prompt %}<bot> {% endif %}")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(words), hidden_size=96, intermediate_size=256, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=4, pad_token_id=0, eos_token_id=1, bos_token_id=None))
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(400):  # learns to count; sees storage questions only with random answers
        batch = [random.choice(COUNT) if random.random() < .8
                 else (random.choice(STORE)[0], random.choice(ZONES)) for _ in range(32)]
        ids = [tok(f"<user> {q} <bot> {a} <eos>", add_special_tokens=False)["input_ids"] for q, a in batch]
        width = max(map(len, ids))
        x = torch.tensor([i + [0] * (width - len(i)) for i in ids])
        model(input_ids=x, labels=x.masked_fill(x == 0, -100)).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    model.save_pretrained(folder)
    tok.save_pretrained(folder)


def main():
    OUT.mkdir(exist_ok=True)
    if not (OUT / "base" / "config.json").exists():
        print("Building the tiny base model")
        tiny_model(OUT / "base")
    line = lambda q, a: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
    ways = ["{}", "please {}", "{} now", "tell me {}", "{} please"]
    train = [line(w.format(q), a) for q, a in STORE for w in ways]
    train += [line(q, a) for q, a in COUNT[16:]] * 2  # a few reminders of the old skill
    test = lambda c, q, a: {"category": c, "messages": [{"role": "user", "content": q}], "answer": a,
                            "must_include": [a]}
    tests = [test("storage", "now " + q, a) for q, a in STORE] + [test("general", q, a) for q, a in COUNT[:16]]
    for name, rows in (("train", train), ("tests", tests)):
        (OUT / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (OUT / "config.yaml").write_text("""model: base
train_data: train.jsonl
tests: tests.jsonl
out: results
sweep: {methods: [lora, rslora, lora+, dora], ranks: [2, 8, 32], extend: 1}
training: {epochs: 25, lr: 0.003, batch: 8, accumulate: 1, versions: 4}
testing: {max_new: 5, leak_similarity: 1.01}
judges: []
""")
    sys.exit(subprocess.run([sys.executable, str(HERE / "tune.py"), str(OUT / "config.yaml")]).returncode)


if __name__ == "__main__":
    main()
