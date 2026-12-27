#!/usr/bin/env python3
"""Compare LoRA versions of one model: what changed inside, and what got better.

    pip install matplotlib
    python track_versions.py --model BASE_MODEL --tests tests.jsonl runs/v1 --out evolution --4bit

Give one or more run folders (all their checkpoints are used) or single adapter
folders. The untouched base model is always included as the starting point.

tests.jsonl has one question per line. Never put these in the training data:
{"category": "field", "messages": [{"role": "user", "content": "..."}],
 "answer": "a good reference answer", "must_include": ["cutoff time"]}

"must_include" is optional: phrases a passing answer has to contain. Use a
"general" category for ordinary questions, to catch the model forgetting things.

Outputs in OUT: evolution.png, scores.csv, answers.csv (every version's answer
to every question side by side, for a human to judge).
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7a4fd0", "#666666"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#f2f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])


def find_versions(paths):
    found = []
    for path in map(Path, paths):
        if (path / "adapter_config.json").exists():
            found.append(path)
            continue
        steps = [c for c in path.glob("checkpoint-*") if (c / "adapter_config.json").exists()]
        if not steps:
            raise SystemExit(f"No LoRA versions found in {path}")
        found += sorted(steps, key=lambda c: int(c.name.split("-")[1]))
    runs = {f.parent.name for f in found}
    names = [f.name.replace("checkpoint-", "step ") for f in found]
    if len(runs) > 1:
        names = [f"{f.parent.name} {n}" for f, n in zip(found, names)]
    if len(set(names)) < len(names):
        names = [str(f) for f in found]
    # Checkpoints of one run belong together; single adapters are one sequence.
    parents = [str(f.parent) for f in found]
    starts = [i for i in range(len(found)) if i == 0 or parents[i] != parents[i - 1]]
    if len(starts) == len(found):
        starts = [0]
    return found, names, starts


# ---------- weights ----------

def load_adapter(folder):
    """{module: (A, B)} where the real weight change of the module is B @ A."""
    cfg = json.loads((folder / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit(f"{folder}: DoRA and per-layer ranks are not supported")
    r = cfg["r"]
    scale = cfg["lora_alpha"] / (math.sqrt(r) if cfg.get("use_rslora") else r)
    raw = load_file(folder / "adapter_model.safetensors")
    return {k.split(".lora_A")[0]: (t.double(), scale * raw[k.replace("lora_A", "lora_B")].double())
            for k, t in raw.items() if ".lora_A" in k}


def inner(x, y, key):
    """<B1 A1, B2 A2> without ever building the full-size matrices."""
    if key not in x or key not in y:
        return 0.0
    (a1, b1), (a2, b2) = x[key], y[key]
    return float(((b1.T @ b2) * (a1 @ a2.T)).sum())


def layer_of(key):
    m = re.search(r"\.(?:layers|h|blocks|block)\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def weight_metrics(adapters, starts):
    keys = sorted(set().union(*adapters))
    n = len(adapters)
    gram = np.array([[sum(inner(x, y, k) for k in keys) for y in adapters] for x in adapters])
    size = np.sqrt(np.diag(gram))
    cosine = gram / np.maximum(np.outer(size, size), 1e-30)
    step = [size[i] if i in starts else  # a new run starts again from the base model
            math.sqrt(max(gram[i, i] + gram[i - 1, i - 1] - 2 * gram[i, i - 1], 0))
            for i in range(n)]
    layers = sorted({layer_of(k) for k in keys} - {None})
    heat = np.array([[math.sqrt(sum(inner(x, x, k) for k in keys if layer_of(k) == l))
                      for x in adapters] for l in layers])
    return size, np.array(step), cosine, layers, heat


# ---------- behaviour ----------

@torch.no_grad()
def run_tests(model, tok, tests, max_new, batch=8):
    out, prompts = [], []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for t in tests:
        prompt = tok.apply_chat_template(t["messages"], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        loss = float("nan")
        if t.get("answer"):
            a = tok(t["answer"] + tok.eos_token, add_special_tokens=False,
                    return_tensors="pt")["input_ids"].to(model.device)
            labels = torch.cat([torch.full_like(p, -100), a], 1)
            loss = float(model(input_ids=torch.cat([p, a], 1), labels=labels).loss)
        prompts.append(p[0])
        out.append({"loss": loss})
    # Answer in batches (padded on the left), similar lengths together
    order = sorted(range(len(tests)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        width = max(len(prompts[i]) for i in ids)
        x = torch.full((len(ids), width), pad, device=model.device)
        mask = torch.zeros_like(x)
        for row, i in enumerate(ids):
            x[row, width - len(prompts[i]):] = prompts[i]
            mask[row, width - len(prompts[i]):] = 1
        g = model.generate(input_ids=x, attention_mask=mask, do_sample=False,
                           max_new_tokens=max_new, pad_token_id=pad)
        for row, i in enumerate(ids):
            text = tok.decode(g[row, width:], skip_special_tokens=True).strip()
            need = tests[i].get("must_include") or []
            out[i]["passed"] = all(n.lower() in text.lower() for n in need) if need else None
            out[i]["text"] = text
    return out


# ---------- picture ----------

def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def draw(names, starts, tests, results, weights, path):
    size, step, cosine, layers, heat = weights
    every = ["base"] + names
    cats = list(dict.fromkeys(t.get("category", "all") for t in tests))
    if len(cats) > len(SERIES):
        raise SystemExit(f"Use at most {len(SERIES)} categories")
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.titlelocation": "left",
                         "axes.titlesize": 12, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(2, 3, figsize=(19, 11), constrained_layout=True)
    fig.suptitle("How the model evolved   |   top: behaviour on your tests   |   bottom: weights",
                 fontsize=14, x=0.01, ha="left")

    def ticks(axis, labels):
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")

    def plot(axis, y, color, label, offset):
        """One line per training run, so separate runs are never joined up."""
        ends = starts[1:] + [len(names)]
        for k, (lo, hi) in enumerate(zip(starts, ends)):
            lo = 0 if k == 0 else lo + offset
            axis.plot(range(lo, hi + offset), y[lo:hi + offset], "o-", color=color, lw=2, ms=8,
                      mec=SURFACE, mew=1.5, label=label if k == 0 else None)

    def legend(axis):
        axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.07), ncols=2,
                    borderaxespad=0)

    def lines(axis, value, title, ylabel):
        drawn = False
        for c, color in zip(cats, SERIES):
            y = [mean([value(r) for t, r in zip(tests, results[v]) if t.get("category", "all") == c])
                 for v in every]
            if np.isfinite(y).any():
                plot(axis, y, color, c, 1)
                drawn = True
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
        ticks(axis, every)
        if drawn and len(cats) > 1:
            legend(axis)
        if not drawn:
            axis.text(.5, .5, "Nothing to score in tests.jsonl", ha="center",
                      transform=axis.transAxes)

    lines(ax[0, 0], lambda r: None if r["passed"] is None else 100 * r["passed"],
          "Tests passed (higher = better)", "% passed")
    ax[0, 0].set_ylim(-4, 104)
    lines(ax[0, 1], lambda r: r["loss"],
          "Loss on reference answers (lower = better)", "loss")

    order = sorted(range(len(tests)), key=lambda i: cats.index(tests[i].get("category", "all")))
    change = np.array([[results[v][i]["loss"] - results["base"][i]["loss"] for v in names]
                       for i in order])
    top = max(float(np.nanmax(np.abs(change))) if np.isfinite(change).any() else 0, 1e-9)
    im = ax[0, 2].imshow(change, aspect="auto", cmap=DIVERGING, vmin=-top, vmax=top,
                         interpolation="nearest")
    ax[0, 2].set_title("Each question vs base (blue = better, red = worse)")
    if len(tests) <= 40:
        ax[0, 2].set_yticks(range(len(tests)),
                            [f"{tests[i].get('category', 'all')} {i + 1}" for i in order], fontsize=8)
    ticks(ax[0, 2], names)
    fig.colorbar(im, ax=ax[0, 2], label="change in loss")

    n = np.arange(len(names))
    plot(ax[1, 0], size, SERIES[0], "from base", 0)
    plot(ax[1, 0], step, SERIES[1], "since previous version", 0)
    ax[1, 0].set_title("How far the weights moved")
    ax[1, 0].set_ylabel("size of weight change")
    ax[1, 0].set_ylim(bottom=0)
    ax[1, 0].grid(axis="y", color=GRID)
    legend(ax[1, 0])
    ticks(ax[1, 0], names)

    im = ax[1, 1].imshow(heat, aspect="auto", cmap=BLUES, vmin=0, interpolation="nearest")
    ax[1, 1].set_title("Which layers changed")
    ax[1, 1].set_ylabel("layer")
    gap = max(1, len(layers) // 16)
    ax[1, 1].set_yticks(range(0, len(layers), gap), layers[::gap])
    ticks(ax[1, 1], names)
    fig.colorbar(im, ax=ax[1, 1], label="size of weight change")

    im = ax[1, 2].imshow(cosine, cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    ax[1, 2].set_title("Similarity between versions (1 = same direction)")
    ax[1, 2].set_yticks(n, names)
    ticks(ax[1, 2], names)
    if len(names) <= 12:
        for i in n:
            for j in n:
                ax[1, 2].text(j, i, f"{cosine[i, j]:.2f}", ha="center", va="center", fontsize=9,
                              color="white" if cosine[i, j] > .6 else INK)
    fig.colorbar(im, ax=ax[1, 2])
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("versions", nargs="+")
    p.add_argument("--model", required=True, help="the base model used in training")
    p.add_argument("--tests", required=True)
    p.add_argument("--out", default="evolution")
    p.add_argument("--max-new", type=int, default=300, help="longest answer, in tokens")
    p.add_argument("--4bit", dest="four_bit", action="store_true")
    a = p.parse_args()

    folders, names, starts = find_versions(a.versions)
    with open(a.tests, encoding="utf-8") as f:
        tests = [json.loads(x) for x in f if x.strip()]
    weights = weight_metrics([load_adapter(f) for f in folders], starts)

    cuda = torch.cuda.is_available()
    half = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    extra = {"device_map": {"": 0}} if cuda else {}
    if a.four_bit:
        from transformers import BitsAndBytesConfig
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=half)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=half if cuda else torch.float32, **extra).eval()

    print("Testing base")
    results = {"base": run_tests(model, tok, tests, a.max_new)}
    for i, (folder, name) in enumerate(zip(folders, names)):
        print("Testing", name)
        if i == 0:
            model = PeftModel.from_pretrained(model, folder, adapter_name="v0").eval()
        else:
            model.load_adapter(folder, adapter_name=f"v{i}")
            model.set_adapter(f"v{i}")
            model.delete_adapter(f"v{i - 1}")
        results[name] = run_tests(model, tok, tests, a.max_new)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cats = list(dict.fromkeys(t.get("category", "all") for t in tests))
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "category", "passed_percent", "reference_loss"])
        for v, rs in results.items():
            for c in cats:
                rows = [r for t, r in zip(tests, rs) if t.get("category", "all") == c]
                w.writerow([v, c, mean([None if r["passed"] is None else 100 * r["passed"]
                                        for r in rows]), mean([r["loss"] for r in rows])])
    with open(out / "answers.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["category", "question", "reference"] + list(results))
        for i, t in enumerate(tests):
            w.writerow([t.get("category", "all"), t["messages"][-1]["content"], t.get("answer", "")]
                       + [rs[i]["text"] for rs in results.values()])
    draw(names, starts, tests, results, weights, out / "evolution.png")

    print("\nversion".ljust(24) + "".join(c.rjust(24) for c in cats) + "   (passed %, loss)")
    for v, rs in results.items():
        line = v.ljust(23)
        for c in cats:
            rows = [r for t, r in zip(tests, rs) if t.get("category", "all") == c]
            ok = mean([None if r["passed"] is None else 100 * r["passed"] for r in rows])
            line += f"{ok:.0f}%, {mean([r['loss'] for r in rows]):.3f}".rjust(24)
        print(line)
    print(f"\nResults in {out}/")


if __name__ == "__main__":
    main()
