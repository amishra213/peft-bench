"""Six common optimisation decisions in spare parts logistics, each with a known best answer.

Every case is a short record of numbers. For five scenarios a cost model prices every
option, so an answer can be judged by accuracy and by excess cost. All cost models are
simplified textbook forms and all parameter values are invented.
"""
import itertools
import math
import random
from functools import lru_cache

NUMBERS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 24, 30, 36, 40, 48, 50, 60, 70, 80, 90, 100, 120, 150,
           200, 250, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 5000]
HOLDING = .02  # holding cost per month, as a share of the part's price


@lru_cache(None)
def poisson(mean):
    """Probabilities of 0, 1, 2, ... demands, far enough out to ignore the rest."""
    p, out = math.exp(-mean), []
    for k in range(int(mean + 10 * math.sqrt(mean) + 15)):
        out.append(p)
        p *= mean / (k + 1)
    return out


def shortage(mean, stock):
    """Expected number of demands beyond the stock."""
    return sum((k - stock) * p for k, p in enumerate(poisson(mean)) if k > stock)


# ---------- 1. demand classification (Syntetos, Boylan and Croston, 2005) ----------

def classify(c):
    slow, uneven = c["interval"] / 100 > 1.32, c["variation"] / 100 > .49
    return {("smooth", "erratic", "intermittent", "lumpy")[2 * slow + uneven]: 0}


# ---------- 2. how many to keep at one location ----------

def base_stock(c):
    """One-for-one replenishment with Poisson demand: holding against shortage cost per month."""
    demand = c["demand"] / 10  # per month
    pipeline = demand * c["leadtime"]
    out = {}
    for s in range(7):
        short = shortage(round(pipeline, 6), s)
        full = 1 - sum(poisson(round(pipeline, 6))[:s]) if s else 1.0  # chance that no part is on the shelf
        out[f"stock{s}"] = HOLDING * c["price"] * (s - pipeline + short) + c["shortage"] * demand * full
    return out


# ---------- 3. where to keep it ----------

SITES = {"central": (1, 24), "regional": (4, 8), "forward": (16, 2)}  # number of sites, hours to customer


def location(c):
    """Pooling saves stock; proximity saves downtime. Each site covers 95% of lead-time demand."""
    out = {}
    for name, (sites, hours) in SITES.items():
        mean = round(c["demand"] / 10 * c["leadtime"] / sites, 6)
        stock, covered = 0, poisson(mean)[0]
        while covered < .95:
            stock += 1
            covered += poisson(mean)[stock]
        stock = max(1, stock)
        out[name] = HOLDING * c["price"] * stock * sites + c["demand"] / 10 * hours * c["downtime"]
    return out


# ---------- 4. how to serve a customer when the local shelf is empty ----------

def sourcing(c):
    """Wait for the normal delivery, take from a neighbour, or ship from the central warehouse."""
    out = {"wait": 24 * c["days"] * c["downtime"], "emergency": 24 * c["downtime"] + c["freight"]}
    if c["neighbour"]:
        # the neighbour may run out while its own replacement is on the way
        risk = 1 - sum(poisson(round(c["neighbourdemand"] / 10 / 2, 6))[:c["neighbour"]])
        out["lateral"] = c["transfer"] * c["downtime"] + 60 + risk * (24 * c["downtime"] + c["freight"])
    return out


# ---------- 5. repair the failed part or buy a new one ----------

def repair(c):
    """A failed repair still costs money and then needs a purchase. Slower routes need more spares."""
    good = c["yield"] / 100
    spare = lambda days: HOLDING * c["price"] * c["demand"] / 10 * days / 30
    return {"repair": c["repaircost"] + (1 - good) * c["price"] + spare(c["repairdays"]),
            "replace": c["price"] + spare(c["buydays"])}


# ---------- 6. the last order before a part goes out of production ----------

def last_buy(c):
    """Newsvendor over the remaining service years: leftover parts against missing ones.

    Shortage is what a missing part costs on top of its normal price."""
    mean = c["yearly"] * c["years"]
    out = {}
    for cover in (60, 80, 100, 120, 150):
        q = round(mean * cover / 100)
        short = shortage(mean, q)
        out[f"cover{cover}"] = c["price"] * (q - mean + short) + c["shortage"] * short
    return out


SCENARIOS = {
    "classify": (classify, {"interval": [100, 120, 150, 200, 250, 300, 400], "variation": [5, 10, 20, 30, 40, 50, 60, 80, 100, 150]}),
    "basestock": (base_stock, {"demand": [1, 2, 3, 5, 8, 10], "leadtime": [1, 2, 3, 4], "price": [100, 300, 1000, 3000],
                               "shortage": [50, 200, 500, 1500, 5000]}),
    "location": (location, {"demand": [2, 5, 10, 20, 40], "leadtime": [1, 2, 3], "price": [100, 500, 2000, 5000],
                            "downtime": [1, 2, 5, 10, 20, 50]}),
    "sourcing": (sourcing, {"downtime": [1, 5, 20, 50, 200], "days": [1, 2, 3, 5], "neighbour": [0, 1, 2, 3],
                            "neighbourdemand": [2, 10, 20], "transfer": [4, 8, 12], "freight": [100, 300, 800]}),
    "repair": (repair, {"price": [200, 500, 1000, 2000, 5000], "repaircost": [100, 250, 500, 800, 1500], "yield": [50, 60, 80, 90],
                        "repairdays": [10, 30, 60, 90], "buydays": [5, 20, 60], "demand": [5, 20, 50]}),
    "lastbuy": (last_buy, {"yearly": [1, 2, 4, 8, 12], "years": [2, 3, 5, 8], "price": [50, 200, 1000, 3000],
                           "shortage": [50, 200, 1000, 5000]}),
}


# ---------- simple rules, as used in practice when nothing is optimised ----------

def rule(name, c):
    if name == "classify":
        return "intermittent"
    if name == "basestock":  # expected lead-time demand plus one
        return f"stock{min(6, math.ceil(c['demand'] / 10 * c['leadtime']) + 1)}"
    if name == "location":  # expensive downtime means close to the customer
        return "forward" if c["downtime"] >= 20 else "regional" if c["downtime"] >= 5 else "central"
    if name == "sourcing":  # a neighbour first, then the central warehouse
        return "lateral" if c["neighbour"] else "emergency"
    if name == "repair":  # repair if it costs less than half of a new part
        return "repair" if c["repaircost"] < .5 * c["price"] else "replace"
    return "cover120"  # expected demand plus a fifth


# ---------- records ----------

def case(name, values):
    model, grid = SCENARIOS[name]
    c = dict(zip(grid, values))
    costs = model(c)
    return {"scenario": name, "case": c, "costs": costs, "best": min(costs, key=costs.get),
            "text": " ".join([name] + [f"{k} {v}" for k, v in c.items()])}


def every_case(name):
    return [case(name, v) for v in itertools.product(*SCENARIOS[name][1].values())]


def labels(name):
    return sorted({o for x in every_case(name) for o in x["costs"]}) if name != "classify" else \
        ["erratic", "intermittent", "lumpy", "smooth"]


def excess(x, answer):
    """Cost of an answer above the best one. An impossible answer is priced as the worst option."""
    return x["costs"].get(answer, max(x["costs"].values())) - x["costs"][x["best"]]


def split(n_train, n_test, seed=0):
    """Training and test cases never share a record. Balanced so rare answers are present."""
    rng, train, test = random.Random(seed), [], []
    for name in SCENARIOS:
        pool = every_case(name)
        rng.shuffle(pool)
        cut = min(n_test, len(pool) // 3)
        test += pool[:cut]
        rest, groups = pool[cut:], {}
        for x in rest:
            groups.setdefault(x["best"], []).append(x)
        want, k = min(n_train, len(rest)), 0
        chosen = []
        while len(chosen) < want:
            chosen += [g[k] for g in groups.values() if len(g) > k]
            k += 1
        train += chosen[:want]
    rng.shuffle(train)
    return train, test
