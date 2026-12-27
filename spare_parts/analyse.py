#!/usr/bin/env python3
"""What do the answers cost? Compares every method with simple rules and a tree model.

    python spare_parts/analyse.py      # after experiment.py run and full.py

Writes docs/spare_parts_methods.csv, docs/spare_parts_scenarios.csv and two figures.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import scenarios as sc  # noqa: E402

WORK, DOCS = HERE / "work", HERE.parent / "docs"
PRICED = [n for n in sc.SCENARIOS if n != "classify"]
TITLE = {"classify": "Demand class", "basestock": "Stock level", "location": "Stock location",
         "sourcing": "Emergency sourcing", "repair": "Repair or replace", "lastbuy": "Last-time buy"}


def measure(cases, answers):
    """Accuracy and excess cost for each scenario, and their averages."""
    hit, extra, best = defaultdict(list), defaultdict(float), defaultdict(float)
    for x, a in zip(cases, answers):
        hit[x["scenario"]].append(a == x["best"])
        extra[x["scenario"]] += sc.excess(x, a)
        best[x["scenario"]] += x["costs"][x["best"]]
    out = {f"acc_{n}": 100 * np.mean(hit[n]) for n in sc.SCENARIOS if hit[n]}
    out.update({f"cost_{n}": 100 * extra[n] / best[n] for n in PRICED if hit[n]})
    out["accuracy"] = np.mean([v for k, v in out.items() if k.startswith("acc_")])
    out["excess"] = np.mean([v for k, v in out.items() if k.startswith("cost_")])
    return out


def trees(train, test, seed):
    """One gradient-boosted tree model per scenario, on the raw numbers."""
    from sklearn.ensemble import GradientBoostingClassifier
    answers = {}
    for n in sc.SCENARIOS:
        a, b = [x for x in train if x["scenario"] == n], [x for x in test if x["scenario"] == n]
        m = GradientBoostingClassifier(random_state=seed, subsample=.8).fit(
            [list(x["case"].values()) for x in a], [x["best"] for x in a])
        answers.update(zip([x["text"] for x in b], m.predict([list(x["case"].values()) for x in b])))
    return [answers[x["text"]] for x in test]


def main():
    import tune
    cfg = tune.load_config(WORK / "config.yaml")
    train, test = sc.split(600, 150)
    tests = tune.read_jsonl(cfg["tests"])
    assert [t["messages"][0]["content"] for t in tests[:len(test)]] == [x["text"] for x in test]
    n = len(test)
    _, final = tune.split_tests(tests, cfg["testing"]["final_share"])
    final = [i for i in final if i < n]

    answers = {}  # version name -> list of result rows
    for f in (WORK / "results" / "answers").glob("*.json"):
        name = re.sub(r"-[0-9a-f]{16}$", "", f.stem)
        answers[name] = json.loads(f.read_text(encoding="utf-8"))
    general = lambda rows: 100 * np.mean([r["passed"] for r in rows[n:]])
    base = general(answers["base"])

    last, table = {}, []
    for name in answers:
        if m := re.fullmatch(r"(.+)_r(\d+)_s(\d+)_step_(\d+)", name):
            key = (m[1], int(m[2]), int(m[3]))
            if key not in last or int(m[4]) > last[key][0]:
                last[key] = (int(m[4]), name)
    runs = defaultdict(list)
    for (method, rank, _), (_, name) in last.items():
        runs[method, rank].append({**measure(test, [r["text"] for r in answers[name][:n]]),
                                   "retention": 100 * general(answers[name]) / base})
    full = json.loads((WORK / "full.json").read_text())["answers"]
    for rows in full.values():
        runs["full fine-tuning", 0].append({**measure(test, [r["text"] for r in rows[:n]]),
                                            "retention": 100 * general(rows) / base})
    for seed in range(3):
        runs["boosted trees", 0].append(measure(test, trees(train, test, seed)))
    runs["simple rules", 0].append(measure(test, [sc.rule(x["scenario"], x["case"]) for x in test]))
    usual = {k: Counter(x["best"] for x in train if x["scenario"] == k).most_common(1)[0][0] for k in sc.SCENARIOS}
    runs["most common answer", 0].append(measure(test, [usual[x["scenario"]] for x in test]))
    runs["base model", 0].append({**measure(test, [r["text"] for r in answers["base"][:n]]), "retention": 100.0})

    order = ["lora", "rslora", "lora+", "dora", "full fine-tuning", "boosted trees", "simple rules", "most common answer", "base model"]
    for (method, rank), rs in sorted(runs.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        row = {"method": method, "rank": rank or "", "runs": len(rs)}
        for k in ("accuracy", "excess", "retention"):
            v = [r[k] for r in rs if k in r]
            row[k] = f"{np.mean(v):.1f}" if v else ""
            row[k + "_sd"] = f"{np.std(v, ddof=1):.1f}" if len(v) > 1 else ""
        table.append(row)
        print({k: v for k, v in row.items()})
    save(DOCS / "spare_parts_methods.csv", table)

    # the selected version, on the cases that played no part in selecting it
    with open(WORK / "results" / "scorecard.csv", encoding="utf-8-sig") as f:
        winner = next(r["version"] for r in csv.DictReader(f) if r["winner"] == "yes")
    held = [test[i] for i in final]
    pick = lambda rows: [rows[i]["text"] for i in final]
    who = {"selected": pick(answers[winner.replace(" ", "_")]), "full fine-tuning": pick(full["0"]),
           "boosted trees": [trees(train, test, 0)[i] for i in final],
           "simple rules": [sc.rule(x["scenario"], x["case"]) for x in held]}
    scored = {k: measure(held, v) for k, v in who.items()}
    (DOCS / "spare_parts_scorecard.csv").write_bytes((WORK / "results" / "scorecard.csv").read_bytes())
    print("\nselected:", winner, "| held-out cases:", len(held))
    rows = []
    for s in sc.SCENARIOS:
        row = {"scenario": s, "cases": sum(x["scenario"] == s for x in held)}
        for k, v in scored.items():
            row[f"{k} accuracy"] = f"{v[f'acc_{s}']:.0f}"
            row[f"{k} excess cost"] = f"{v[f'cost_{s}']:.1f}" if s in PRICED else ""
        rows.append(row)
        print(row)
    print({k: (round(v["accuracy"], 1), round(v["excess"], 1)) for k, v in scored.items()})
    save(DOCS / "spare_parts_scenarios.csv", rows)
    right = {k: np.array([100.0 * (a == x["best"]) for a, x in zip(v, held)]) for k, v in who.items()}
    for other in ("boosted trees", "full fine-tuning", "simple rules"):
        gap, _, (lo, hi) = tune.paired(right["selected"], right[other])
        print(f"selected minus {other}: {gap:+.1f} points (95% interval {lo:+.1f} to {hi:+.1f})")
    figures(runs, scored)


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def figures(runs, scored):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, green, gray = "#257de0", "#f47230", "#00b894", "#b5b5b5"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "axes.edgecolor": "#c8c8c8", "text.color": "#191919", "axes.titlesize": 12.5, "font.size": 11})
    names = {"lora": "LoRA", "rslora": "rsLoRA", "lora+": "LoRA+", "dora": "DoRA"}
    setups = [(m, r) for m in names for r in (2, 8, 32)]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.9), constrained_layout=True)
    for a, k, title in ((ax[0], "accuracy", "(a) Decisions matching the optimum, %"),
                        (ax[1], "excess", "(b) Cost above the optimum, %"), (ax[2], "retention", "(c) General ability kept, %")):
        for i, s in enumerate(setups):
            v = [r[k] for r in runs[s]]
            a.bar(i, np.mean(v), .66, color=blue)
            a.plot([i] * len(v), v, "o", ms=5, color="#191919", mec="white", mew=.8)
        refs = [("full fine-tuning", orange, "-")] + ([("boosted trees", green, "--")] if k != "retention" else [])
        refs += [("simple rules", "#666666", ":")] if k == "accuracy" else []
        for name, c, ls in refs:
            a.axhline(np.mean([r[k] for r in runs[name, 0]]), color=c, ls=ls, lw=2, label=name)
        a.set_xticks(range(len(setups)), [f"{r}\n{names[m]}" if r == 8 else str(r) for m, r in setups])
        for x in (2.5, 5.5, 8.5):
            a.axvline(x, color="#e3e3e3", lw=1)
        a.set_title(title, pad=30)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#ececec")
        a.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=.2, fontsize=10)
    ax[1].set_xlabel("method and rank (dots: single runs)")
    fig.savefig(DOCS / "spare_parts_methods.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
    show = [("selected", blue), ("boosted trees", green), ("simple rules", gray)]
    for a, prefix, keys, title in ((ax[0], "acc_", list(sc.SCENARIOS), "(a) Decisions matching the optimum, %"),
                                   (ax[1], "cost_", PRICED, "(b) Cost above the optimum, % (bars cut at 60)")):
        top = 60 if prefix == "cost_" else 100
        for j, (name, c) in enumerate(show):
            for i, s in enumerate(keys):
                v = scored[name][prefix + s]
                a.bar(i + (j - 1) * .27, min(v, top), .25, color=c, label={"selected": "selected fine-tuned model"}.get(name, name) if i == 0 else None)
                a.text(i + (j - 1) * .27, min(v, top) + top * .01, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5)
        a.set_ylim(0, top * 1.1)
        a.set_xticks(range(len(keys)), [TITLE[s].replace(" ", "\n", 1) for s in keys])
        a.set_title(title, pad=30)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#ececec")
        a.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=.2)
    fig.savefig(DOCS / "spare_parts_scenarios.png", dpi=130)


if __name__ == "__main__":
    main()
