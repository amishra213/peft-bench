#!/usr/bin/env python3
"""Draw the README figures: python figures.py (needs docs/decomposition.csv)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle

DOCS = Path(__file__).resolve().parent / "docs"
INK, MUTED, FROZEN = "#191919", "#5c5c5c", "#d4d7da"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": "#c8c8c8", "axes.titlelocation": "left", "axes.titlesize": 13,
                     "font.size": 11.5, "mathtext.fontset": "cm", "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, color, label, size=17):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=INK, lw=1))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size,
            color="white" if color == BLUE else INK)


def methods():
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), constrained_layout=True)
    text = {"LoRA": (r"$\alpha/r$", r"$W' = W_0 + \frac{\alpha}{r}\,BA$", "One learning rate for A and B"),
            "rsLoRA": (r"$\alpha/\sqrt{r}$", r"$W' = W_0 + \frac{\alpha}{\sqrt{r}}\,BA$",
                       "Only the scaling differs: it shrinks more slowly as rank grows"),
            "LoRA+": (r"$\alpha/r$", r"$W' = W_0 + \frac{\alpha}{r}\,BA,\quad \eta_B = \lambda\,\eta_A$",
                      "Same model as LoRA. B takes larger steps than A"),
            "DoRA": (r"$\alpha/r$", r"$W' = m \odot \frac{W_0 + \frac{\alpha}{r}BA}{\Vert W_0 + \frac{\alpha}{r}BA\Vert}$",
                     "BA steers the direction. A separate vector m sets the magnitude")}
    for ax, (name, (scale, formula, note)) in zip(axes.flat, text.items()):
        ax.set(xlim=(0, 13), ylim=(-.4, 5.75))
        ax.axis("off")
        ax.set_title(name, fontsize=17, fontweight="bold")
        x0 = 1.9 if name == "DoRA" else .3
        if name == "DoRA":
            box(ax, .3, 2, .5, 3, BLUE, "m")
            ax.text(1.27, 3.5, r"$\odot$", fontsize=20, ha="center", va="center")
        box(ax, x0, 2, 3, 3, FROZEN, r"$W_0$", 20)
        ax.text(x0 + 1.5, 1.65, "frozen", ha="center", va="top", color=MUTED)
        ax.text(x0 + 3.45, 3.5, "+", fontsize=20, ha="center", va="center")
        ax.text(x0 + 4.6, 3.5, scale, fontsize=20, ha="center", va="center")
        box(ax, x0 + 5.6, 2, .8, 3, ORANGE, "B")
        box(ax, x0 + 6.65, 4.2, 3, .8, ORANGE, "A")
        ax.text(x0 + 6, 1.65, r"$d_{out}\times r$", ha="center", va="top", color=MUTED)
        ax.text(x0 + 8.15, 4.05, r"$r\times d_{in}$", ha="center", va="top", color=MUTED)
        if name == "LoRA+":
            ax.text(x0 + 6, 5.2, r"rate $\lambda\eta$", ha="center", va="bottom", color=ORANGE, fontsize=13)
            ax.text(x0 + 8.15, 5.2, r"rate $\eta$", ha="center", va="bottom", color=ORANGE, fontsize=13)
        if name == "DoRA":
            for a, s in ((x0 - .2, 1), (x0 + 9.85, -1)):
                ax.plot([a + .15 * s, a, a, a + .15 * s], [5.2, 5.2, 1.8, 1.8], color=INK, lw=1.3)
            ax.text(x0 + 10, 1.75, "row norm = 1", color=MUTED, ha="right", va="top")
        ax.text(.3, .75, formula, fontsize=17, va="center")
        ax.text(.3, -.15, note, color=MUTED, va="center")
    fig.savefig(DOCS / "methods.png", dpi=140)


def geometry():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), constrained_layout=True)
    w = np.array([2.6, 1.0])
    turn = lambda v, d: np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]]) @ v
    d = np.deg2rad(34)
    cases = [("Magnitude only: rescaling", 1.45 * w, r"$w' = c\,w$", "Same input pattern, stronger or weaker response"),
             ("Direction only: rotation", turn(w, d), r"$\Vert w'\Vert = \Vert w\Vert$", "Responds to a different input pattern"),
             ("Both: a general update", 1.3 * turn(w, d), r"$w' = w + \Delta w$", "LoRA couples the two. DoRA gives each its own parameters")]
    for ax, (title, new, formula, note) in zip(axes, cases):
        ax.set(xlim=(-.35, 4.3), ylim=(-.35, 3.5), aspect="equal", title=title)
        ax.axis("off")
        a0, a1 = np.rad2deg(np.arctan2(w[1], w[0])), np.rad2deg(np.arctan2(new[1], new[0]))
        t = np.deg2rad(np.linspace(0, 80, 60))
        ax.plot(np.hypot(*w) * np.cos(t), np.hypot(*w) * np.sin(t), color="#c8c8c8", ls="--", lw=1.2)
        for v, c, lab in ((new, ORANGE, "$w'$"), (w, BLUE, "$w$")):
            ax.add_patch(FancyArrowPatch((0, 0), v, arrowstyle="-|>", mutation_scale=20, lw=2.6, color=c, shrinkA=0, shrinkB=0))
        ax.text(*(w * (.62 if a1 - a0 < 1 else 1.05) - ([0, .28] if a1 - a0 < 1 else [0, .16])), "$w$", fontsize=18, color=BLUE)
        ax.text(*(new * 1.04 + [0, .02]), "$w'$", fontsize=18, color=ORANGE)
        if a1 - a0 > 1:
            ax.add_patch(Arc((0, 0), 2, 2, theta1=a0, theta2=a1, color=INK, lw=1.4))
            m = np.deg2rad((a0 + a1) / 2)
            ax.text(1.17 * np.cos(m), 1.17 * np.sin(m), r"$\theta$", fontsize=16, va="center")
        ax.text(0, 3.25, formula, fontsize=17, va="center")
        ax.text(0, -.3, note, color=MUTED, va="center", fontsize=11)
    fig.savefig(DOCS / "direction_magnitude.png", dpi=140)


def measured():
    with open(DOCS / "decomposition.csv") as f:
        rows = [r for r in csv.DictReader(f)]
    rows = [r for r in rows if r["method"] in ("lora", "rslora", "dora") and r["rank"] != "1"]
    names = {"lora": "LoRA", "rslora": "rsLoRA", "dora": "DoRA"}
    x, labels = np.arange(len(rows)), [f"{names[r['method']]}\nr = {r['rank']}" for r in rows]
    get = lambda k: [float(r[k]) for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for a, k, title, unit in ((ax[0], "rotation_degrees", "(a) Median rotation of a weight row", "degrees"),
                              (ax[1], "rescaling_percent", "(b) Median change in row magnitude", "percent")):
        a.bar(x, get(k), .62, color=BLUE)
        for i, v in zip(x, get(k)):
            a.text(i, v, f"{v:.0f}", ha="center", va="bottom")
        a.set_title(title)
        a.set_ylabel(unit)
    for off, k, c, lab in ((-.2, "direction_only_task", ORANGE, "direction change only"),
                           (.2, "magnitude_only_task", BLUE, "magnitude change only")):
        ax[2].bar(x + off, get(k), .38, color=c, label=lab)
    ax[2].set_title("(c) Task accuracy when one component is applied alone", pad=30)
    ax[2].set_ylabel("percent")
    ax[2].legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=.2)
    for a in ax:
        a.set_xticks(x, labels, fontsize=10)
        a.grid(axis="y", color="#ececec")
        a.set_axisbelow(True)
    fig.savefig(DOCS / "decomposition.png", dpi=140)


if __name__ == "__main__":
    methods()
    geometry()
    measured()
