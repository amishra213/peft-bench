#!/usr/bin/env python3
"""Ready-made test cases for tune.py, with exact answers.

    python examples/prepare.py routing     order routing: warehouse, store, split or backorder (made-up data)
    python examples/prepare.py service     next step for a service agent (ABCD, ASAPP, MIT licence)
    python examples/prepare.py search      does this product match this search? (WANDS, Wayfair, MIT licence)

Each creates a folder with train.jsonl, tests.jsonl and config.yaml. Set 'model'
in config.yaml, then run: python tune.py examples/routing/config.yaml
Every answer has one correct label, so no judges are needed.
"""
import argparse
import csv
import gzip
import io
import json
import random
import urllib.request
from pathlib import Path

from general_questions import GENERAL

GITHUB = "https://raw.githubusercontent.com/"


def item(system, user, answer, label=None, category=None):
    out = {"messages": [{"role": "user", "content": f"{system}\n\n{user}"}]}
    if category:  # a test
        return {"category": category, **out, "answer": answer, "must_include": [label]}
    out["messages"].append({"role": "assistant", "content": answer})
    return out


# ---------- order routing ----------

POLICY = """Routing policy used to create the correct answers (the model is not shown this):
1. Stores always keep 1 unit back for walk-in customers. The warehouse does not.
2. PICKUP: use the requested store if it can cover the full quantity. Otherwise use the
   nearest other store within 15 km that can. Otherwise backorder.
3. DELIVERY: a location is usable if it can arrive by the promised day. A store must also
   have 20 or fewer open orders.
4. If a usable store has the item on clearance and covers the full quantity, use it.
   If there are several, use the nearest.
5. Otherwise the warehouse, if usable and it covers the full quantity.
6. Otherwise the nearest usable store that covers the full quantity.
7. Otherwise split, if usable locations together cover the quantity. Otherwise backorder.
"""


def route(o):
    free = lambda n: n["stock"] if n["name"] == "Warehouse" else max(0, n["stock"] - 1)
    q, stores = o["qty"], [n for n in o["nodes"] if n["name"] != "Warehouse"]
    if o["pickup"]:
        want = next(n for n in stores if n["name"] == o["pickup"])
        if free(want) >= q:
            return want["name"], "the requested store can cover the order and keep its reserve unit"
        near = sorted((n for n in stores if n is not want and n["km"] <= 15 and free(n) >= q),
                      key=lambda n: n["km"])
        if near:
            return near[0]["name"], f"{want['name']} cannot cover the order, and this is the nearest store within 15 km that can"
        return "Backorder", "no store within reach can cover the order and keep its reserve unit"
    ok = [n for n in o["nodes"] if n["days"] <= o["promise"]
          and (n["name"] == "Warehouse" or n["orders"] <= 20)]
    full = sorted((n for n in ok if free(n) >= q), key=lambda n: n["km"])
    sale = [n for n in full if n["clearance"]]
    if sale:
        return sale[0]["name"], "it covers the order in time and clears markdown stock"
    if any(n["name"] == "Warehouse" for n in full):
        return "Warehouse", "it covers the full order in time and no clearance stock is available"
    if full:
        return full[0]["name"], "the warehouse cannot do it, and this is the nearest store that covers the order in time"
    if sum(free(n) for n in ok) >= q:
        return "Split", "no single location can cover the order in time, but several together can"
    return "Backorder", "the usable locations together do not have enough stock"


def routing(rng, n_train, n_test):
    system = ("You route retail orders under the company's routing policy. Reply with\n"
              "Route: <location name, Split, or Backorder>\nReason: <one sentence>")
    skus = ["running shoes", "winter jacket", "coffee machine", "desk lamp", "backpack",
            "yoga mat", "headphones", "rain boots", "blender", "wool scarf"]

    def order():
        stores = rng.sample(["Store North", "Store South", "Store Harbour", "Store Mall",
                             "Store Station", "Store Airport"], 3)
        nodes = [{"name": "Warehouse", "stock": rng.choice([0, 0, 1, 2, 5, 40]), "km": rng.randint(60, 400),
                  "days": rng.randint(1, 4), "orders": rng.randint(50, 900), "clearance": False}]
        for s in stores:
            nodes.append({"name": s, "stock": rng.choice([0, 1, 1, 2, 3, 4, 6]), "km": rng.randint(1, 30),
                          "days": rng.randint(1, 3), "orders": rng.randint(2, 35),
                          "clearance": rng.random() < .15})
        if len({n["km"] for n in nodes}) < 4:
            return order()
        return {"qty": rng.choice([1, 1, 1, 2, 2, 3, 4]), "promise": rng.randint(1, 4), "sku": rng.choice(skus),
                "pickup": rng.choice(stores) if rng.random() < .3 else None, "nodes": nodes}

    def text(o):
        head = (f"Order: {o['qty']} x {o['sku']}. " + (f"Customer wants to collect from {o['pickup']}."
                if o["pickup"] else f"Home delivery, promised within {o['promise']} day(s)."))
        rows = [f"- {n['name']}: {n['stock']} in stock, {n['km']} km away, delivers in {n['days']} day(s), "
                f"{n['orders']} open orders" + (", item on clearance" if n["clearance"] else "")
                for n in o["nodes"]]
        return "\n".join([head] + rows)

    kind = lambda r, o: r if not r.startswith("Store") else "pickup" if o["pickup"] else "store delivery"
    buckets, seen = {}, set()
    total = n_train + n_test
    for _ in range(total * 60):  # balance the outcomes, so guessing the common one fails
        o = order()
        r, why = route(o)
        t, b = text(o), buckets.setdefault(kind(r, o), [])
        if t not in seen and len(b) < total // 5 + 1:
            seen.add(t)
            b.append((t, r, why))
    rows = [x for b in buckets.values() for x in b]
    rng.shuffle(rows)
    rows = rows[:total]
    make = lambda x, c=None: item(system, x[0], f"Route: {x[1]}\nReason: {x[2]}.", f"Route: {x[1]}", c)
    return [make(x) for x in rows[n_test:]], [make(x, "routing") for x in rows[:n_test]]


# ---------- service agent ----------

def download(url):
    print("Downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def service(rng, n_train, n_test):
    data = json.loads(gzip.decompress(download(GITHUB + "asappresearch/abcd/master/data/abcd_v1.1.json.gz")))
    actions = sorted({t["targets"][2] for c in data["train"] for t in c["delexed"]
                      if t["targets"][1] == "take_action"})
    system = ("You assist an online clothing shop's service agent. Read the chat and name the next "
              "system action.\nReply with\nAction: <action>\nDetails: <values to enter, or none>\n\n"
              "Actions: " + ", ".join(actions))

    def steps(convos):
        out = {}
        for c in convos:
            lines = []
            for (who, said), turn in zip(c["original"], c["delexed"]):
                _, kind, action, values, _ = turn["targets"]
                if kind == "take_action" and lines:
                    out.setdefault(action, []).append(("\n".join(lines[-16:]), action, ", ".join(values) or "none"))
                lines.append(f"{who}: {said}")
        return out

    def sample(groups, n):  # even spread over the actions, common ones do not dominate
        for g in groups.values():
            rng.shuffle(g)
        rows, i = [], 0
        while len(rows) < n and any(len(g) > i for g in groups.values()):
            rows += [g[i] for g in groups.values() if len(g) > i]
            i += 1
        rng.shuffle(rows)
        return rows[:n]

    make = lambda x, c=None: item(system, x[0], f"Action: {x[1]}\nDetails: {x[2]}", f"Action: {x[1]}", c)
    return ([make(x) for x in sample(steps(data["train"]), n_train)],
            [make(x, "service") for x in sample(steps(data["test"]), n_test)])


# ---------- product search ----------

def search(rng, n_train, n_test):
    csv.field_size_limit(10 ** 7)
    table = lambda f: list(csv.DictReader(io.StringIO(
        download(GITHUB + f"wayfair/WANDS/main/dataset/{f}.csv").decode("utf-8")), delimiter="\t"))
    queries = {q["query_id"]: q["query"] for q in table("query")}
    products = {p["product_id"]: p for p in table("product")}
    labels = table("label")
    ids = sorted(queries)
    rng.shuffle(ids)
    held = set(ids[:len(ids) // 5])  # test searches never appear in training
    system = ("You check search results for a furniture and home shop. Does the product match the search?\n"
              "Exact = everything asked for. Partial = right kind of thing, but some detail differs. "
              "Irrelevant = not what was asked for.\nReply with\nMatch: <Exact, Partial or Irrelevant>")

    def sample(test, n):
        rows = []
        for label in ("Exact", "Partial", "Irrelevant"):
            pool = [r for r in labels if r["label"] == label and (r["query_id"] in held) == test]
            rows += rng.sample(pool, n // 3)
        rng.shuffle(rows)
        return rows

    def make(r, c=None):
        p = products[r["product_id"]]
        about = " ".join((p["product_description"] or "").split()[:60]) or "none"
        return item(system, f"Search: {queries[r['query_id']]}\nProduct: {p['product_name']}\n"
                    f"Type: {p['product_class'] or 'unknown'}\nDescription: {about}",
                    f"Match: {r['label']}", f"Match: {r['label']}", c)
    return [make(r) for r in sample(False, n_train)], [make(r, "search") for r in sample(True, n_test)]


CONFIG = """# {title}
model: YOUR/BASE-MODEL        # Hugging Face name or local folder (a chat/instruct model)
four_bit: true                # needs an NVIDIA GPU
train_data: train.jsonl
tests: tests.jsonl
out: results
sweep: {{ranks: [8, 16, 32], seeds: [0], extend: 1}}
training: {{epochs: 2, lr: 0.0002, batch: 4, accumulate: 2, versions: 3, max_len: 1536}}
testing: {{max_new: 60, final_share: 0.3, leak_similarity: {leak}}}
select: {{min_retention: 0.9}}
judges: []                    # every answer has one correct label, so phrases are enough
"""

CASES = {"routing": (routing, "Omnichannel order routing", 1.01),  # orders look alike by design; only exact repeats count
         "service": (service, "Service agent: next step under company policy", 0.95),
         "search": (search, "Product search relevance", 0.95)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", choices=CASES)
    p.add_argument("--train", type=int, default=1800)
    p.add_argument("--tests", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    make, title, leak = CASES[a.case]
    train, tests = make(random.Random(a.seed), a.train, a.tests)
    tests += [{"category": "general", "messages": [{"role": "user", "content": q}], "answer": x,
               "must_include": [x]} for q, x in GENERAL]
    out = Path(__file__).parent / a.case
    out.mkdir(exist_ok=True)
    for name, rows in (("train", train), ("tests", tests)):
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                                           encoding="utf-8")
    if not (out / "config.yaml").exists():
        (out / "config.yaml").write_text(CONFIG.format(title=title, leak=leak), encoding="utf-8")
    if a.case == "routing":
        (out / "policy.txt").write_text(POLICY, encoding="utf-8")
    print(f"{out}/: {len(train)} training examples, {len(tests)} tests")


if __name__ == "__main__":
    main()
