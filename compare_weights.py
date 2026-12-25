#!/usr/bin/env python3
"""Compare the weights of two open-weight models and draw the result.

Usage:
    pip install numpy matplotlib huggingface_hub
    python compare_weights.py MODEL_A MODEL_B --out report

MODEL_A / MODEL_B: a local folder holding .safetensors files, or a Hugging Face
repo id (downloaded on first use). No GPU or PyTorch needed: tensors are read
from disk one at a time.

Outputs: report/comparison.png and report/metrics.csv
"""
import argparse
import csv
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2"}
LAYER = re.compile(r"(?:^|\.)(?:layers|h|blocks|block)\.(\d+)\.(.+)$")


class Model:
    """Lazy reader for a folder of safetensors files."""

    def __init__(self, source):
        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(
                source, allow_patterns=["*.safetensors", "*.json"]))
        self.name = Path(source).name
        self.index, self.skipped = {}, 0
        for file in sorted(folder.glob("*.safetensors")):
            with open(file, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                if info["dtype"] not in DTYPES:
                    self.skipped += 1  # integer / quantized storage
                    continue
                self.index[key] = (file, 8 + size + info["data_offsets"][0],
                                   info["dtype"], tuple(info["shape"]))
        if not self.index:
            raise SystemExit(f"No readable float safetensors in {source}")

    def shape(self, key):
        return self.index[key][3]

    def load(self, key):
        file, offset, dtype, shape = self.index[key]
        raw = np.fromfile(file, DTYPES[dtype], int(np.prod(shape)), offset=offset)
        if dtype == "BF16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32).reshape(shape)


def locate(key):
    """Split a tensor name into (layer number or None, component name)."""
    m = LAYER.search(key)
    if not m:
        return None, key.removesuffix(".weight")
    part = re.sub(r"\.\d+(?=\.|$)", ".*", m.group(2))  # pool MoE experts
    return int(m.group(1)), part.removesuffix(".weight")


def top_svd(w, k, rng):
    """Randomized SVD: top-k left singular vectors and singular values."""
    q = np.linalg.qr(w @ rng.standard_normal((w.shape[1], k + 10), dtype=np.float32))[0]
    for _ in range(3):
        q = np.linalg.qr(w @ np.linalg.qr(w.T @ q)[0])[0]
    u, s, _ = np.linalg.svd(q.T @ w, full_matrices=False)
    return (q @ u)[:, :k], s[:k]


def describe(w, k, rng):
    """Shape-independent statistics, usable across different architectures."""
    fro = float(np.linalg.norm(w))
    out = {"rms": fro / np.sqrt(w.size), "stable_rank": np.nan}
    u = None
    if w.ndim == 2 and min(w.shape) > 1 and fro > 0:
        k = min(k, max(1, min(w.shape) // 4))
        u, s = top_svd(w, k, rng)
        out["stable_rank"] = fro ** 2 / float(s[0]) ** 2 / min(w.shape)
    return out, u


def compare(a, b, k):
    layers = {}
    for tag, model in (("a", a), ("b", b)):
        found = [locate(x)[0] for x in model.index]
        layers[tag] = max([x for x in found if x is not None], default=0)

    direct, stats = [], []
    keys = sorted(set(a.index) | set(b.index))
    for n, key in enumerate(keys, 1):
        print(f"\r[{n}/{len(keys)}] {key[:70]:<70}", end="", flush=True)
        layer, part = locate(key)
        loaded = {}
        for tag, model in (("a", a), ("b", b)):
            if key not in model.index:
                continue
            w = model.load(key)
            # Same projection for both models, so identical tensors score exactly 1
            st, u = describe(w, k, np.random.default_rng(0))
            loaded[tag] = (w, u)
            depth = None if layer is None else layer / max(layers[tag], 1)
            stats.append(dict(model=tag, layer=layer, depth=depth, part=part, **st))
        if len(loaded) == 2 and a.shape(key) == b.shape(key):
            (wa, ua), (wb, ub) = loaded["a"], loaded["b"]
            na, nb = np.linalg.norm(wa), np.linalg.norm(wb)
            cos = float(np.vdot(wa, wb) / (na * nb)) if na and nb else np.nan
            overlap = np.nan
            if ua is not None:
                overlap = float(np.linalg.norm(ua.T @ ub) ** 2 / ua.shape[1])
            direct.append(dict(
                tensor=key, layer=layer, part=part, params=wa.size, cosine=cos,
                relative_change=float(np.linalg.norm(wa - wb) / na) if na else np.nan,
                norm_ratio=float(nb / na) if na else np.nan,
                subspace_overlap=overlap))
    print()
    return direct, stats


def grid(rows, field):
    """Average a metric into a component x layer matrix."""
    cells = defaultdict(list)
    for r in rows:
        if r["layer"] is not None and np.isfinite(r[field]):
            cells[r["part"], r["layer"]].append(r[field])
    if not cells:
        return None, []
    parts = sorted({p for p, _ in cells})
    out = np.full((len(parts), max(l for _, l in cells) + 1), np.nan)
    for (p, l), values in cells.items():
        out[parts.index(p), l] = np.mean(values)
    return out, parts


def verdict(direct):
    big = [r for r in direct if np.isfinite(r["subspace_overlap"])]
    if not big:
        return None, "No matching shapes: only the spectral comparison applies"
    cos = float(np.average([r["cosine"] for r in big], weights=[r["params"] for r in big]))
    if cos > 0.9:
        text = "Shared lineage: the change maps are meaningful"
    elif cos > 0.2:
        text = "Partly related: read the change maps with care"
    else:
        text = "Likely trained independently: ignore the change maps, use the spectral panels"
    return cos, text


def draw(a, b, direct, stats, path):
    cos, text = verdict(direct)
    fig, axes = plt.subplots(2, 2, figsize=(17, 11), constrained_layout=True)
    head = f"{a.name}  vs  {b.name}\n{text}"
    if cos is not None:
        head += f" (weighted cosine {cos:.3f})"
    fig.suptitle(head, fontsize=14)

    for ax, field, title, cmap in (
            (axes[0, 0], "relative_change", "Relative change  |B - A| / |A|", "magma"),
            (axes[0, 1], "subspace_overlap", "Overlap of dominant directions (1 = same)", "viridis")):
        m, parts = grid(direct, field)
        ax.set_title(title)
        if m is None:
            ax.text(.5, .5, "No tensors with matching name and shape", ha="center")
            ax.set_axis_off()
            continue
        top = 1 if field == "subspace_overlap" else max(float(np.nanpercentile(m, 98)), 1e-9)
        im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=top, interpolation="nearest")
        ax.set_yticks(range(len(parts)), parts, fontsize=8)
        ax.set_xlabel("Layer")
        fig.colorbar(im, ax=ax)

    for ax, field, title in (
            (axes[1, 0], "stable_rank", "Stable rank / full rank (higher = information more spread out)"),
            (axes[1, 1], "rms", "Weight size (RMS)")):
        for tag, model, color in (("a", a, "#2563eb"), ("b", b, "#ea580c")):
            by_depth = defaultdict(list)
            for r in stats:
                if (r["model"] == tag and r["depth"] is not None
                        and np.isfinite(r["stable_rank"]) and np.isfinite(r[field])):
                    by_depth[r["depth"]].append(r[field])
            x = sorted(by_depth)
            if x:
                ax.plot(x, [np.median(by_depth[d]) for d in x], "o-", ms=3,
                        color=color, label=model.name)
                ax.fill_between(x, [np.percentile(by_depth[d], 25) for d in x],
                                [np.percentile(by_depth[d], 75) for d in x],
                                color=color, alpha=.15)
        ax.set_title(title)
        ax.set_xlabel("Depth through network (0 = first layer, 1 = last)")
        ax.grid(alpha=.3)
        if ax.lines:
            ax.legend()
    fig.savefig(path, dpi=150)
    return cos, text


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_a")
    p.add_argument("model_b")
    p.add_argument("--out", default="report")
    p.add_argument("--k", type=int, default=32, help="dominant directions to compare")
    args = p.parse_args()

    a, b = Model(args.model_a), Model(args.model_b)
    for m in (a, b):
        if m.skipped:
            print(f"Warning: {m.name}: skipped {m.skipped} integer/quantized tensors")
    direct, stats = compare(a, b, args.k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if direct:
        with open(out / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(direct[0]))
            writer.writeheader()
            writer.writerows(direct)
    cos, text = draw(a, b, direct, stats, out / "comparison.png")
    print(text + (f" (weighted cosine {cos:.3f})" if cos is not None else ""))
    print(f"Matched {len(direct)} tensors. Results in {out}/")


if __name__ == "__main__":
    main()
