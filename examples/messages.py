#!/usr/bin/env python3
"""Example: read a messy customer message and pick the right next action.

    pip install numpy scikit-learn
    python examples/messages.py                      score the simple methods
    python examples/messages.py --export             write data to fine-tune a model

The design: a model reads the message, plain code decides. Policy stays in code,
where it can be checked and changed; only the reading is learned.

Everything here is invented. Training and test messages use different wording.
"""
import argparse
import json
import random
import re
from pathlib import Path

# ---------- what customers write: (training wording, test wording) ----------

SAY = {
    "late": (["Where is my order?", "I ordered ages ago and nothing has come.", "Still waiting for my parcel.",
              "The tracking has not moved for days.", "When will it arrive? We leave on Friday.",
              "My delivery is late.", "No sign of the courier again today.", "Wo bleibt meine Bestellung?",
              "Var är mitt paket?", "The delivery date has passed."],
             ["The party is tomorrow and I still have nothing to give her.",
              "It said Tuesday. It is now Thursday.", "Any news? The status just says 'in transit'.",
              "Mein Paket ist immer noch nicht da.", "Is this thing ever going to turn up?"]),
    "missing": (["There is a part missing.", "Only one of the two boxes arrived.", "The lamp came but not the shade.",
                 "I got half of my order.", "The screws were not in the package.",
                 "One item is missing from the delivery.", "Es fehlt ein Teil.", "En sak saknas i leveransen.",
                 "You forgot to send the charger.", "I received the desk but not the chair."],
                ["Opened everything up and there is no cable in there.",
                 "I paid for three things and two turned up.", "The driver gave me the small box, where is the big one?",
                 "Der zweite Karton ist nicht dabei.", "The bolts are nowhere to be found."]),
    "damaged": (["It arrived damaged.", "The box was crushed and the lid is cracked.", "There is a big dent in it.",
                 "The packaging was torn and the product is scratched.", "It is broken, straight out of the box.",
                 "The glass has a crack.", "Das Gerät ist beschädigt angekommen.", "Produkten var trasig när den kom.",
                 "One corner is smashed.", "The courier must have dropped it, it is bent."],
                ["Unpacked it and there is a hole in the side.", "Looks like a forklift went through it.",
                 "The door will not close, it has been squashed.", "Leider hat der Deckel einen Riss.",
                 "The frame is warped, clearly happened on the way here."]),
    "return": (["I want to return this.", "It does not fit in my kitchen. How do I send it back?", "I changed my mind.",
                "Can I get a refund if I send it back?", "Wrong size, I would like to return it.",
                "Please tell me how to return my order.", "Ich möchte das zurückschicken.",
                "Jag vill lämna tillbaka varan.", "I ordered the wrong model.", "It is too big, I do not want to keep it."],
               ["Turns out we already have one, so this can go back.", "Not what I expected. How do I get my money back?",
                "My wife hates the colour. Can you take it back?", "Passt leider nicht in unseren Flur, was nun?",
                "It is a lovely thing but no good for our ceiling height."]),
    "address": (["I need to change the delivery address.", "I typed the wrong street number.",
                 "Can you send it to my office instead?", "We have moved, please update the address.",
                 "The postcode on my order is wrong.", "Please deliver to a different address.",
                 "Ich habe die falsche Adresse angegeben.", "Fel adress på min order.",
                 "Can it go to my neighbour's house?", "I put my old address by mistake."],
                ["Autofill put in my parents' place. I live elsewhere.", "Could the driver bring it to number 14, not 41?",
                 "We will be at my sister's that week, can it go there?", "Bitte an meine Arbeit liefern statt nach Hause.",
                 "I am not at that flat any more."]),
    "refund": (["Where is my refund?", "I sent it back two weeks ago and have no money yet.",
                "When will I be paid back?", "You received my return but I have not been refunded.",
                "My refund has not arrived.", "The money is still not in my account.",
                "Wann bekomme ich mein Geld zurück?", "När får jag min återbetalning?",
                "The return was delivered, what about my refund?", "I am still waiting for my refund."],
               ["You have had the item since the 3rd. My bank shows nothing.", "I returned the lamp, has the payment gone out?",
                "Rücksendung ist bei euch, Erstattung fehlt noch.", "Still out of pocket for something you already have back.",
                "How long do you take to pay people back?"]),
    "safety": (["It gave me an electric shock.", "The plug got so hot it melted.",
                "The shelf fell off the wall and hit someone.", "There was smoke coming out of it.",
                "The blade cover came loose while I was using it.", "The chair collapsed and I hurt my back.",
                "Das Gerät hat angefangen zu rauchen.", "Jag fick en stöt av lampan.",
                "The battery swelled up and burst.", "My daughter cut her hand on a sharp edge."],
               ["We smelled burning and pulled it out of the socket.", "The ladder gave way with my son on it.",
                "Sparks flew when I switched it on.", "Beim Einschalten gab es einen Knall und Funken.",
                "The glass door exploded in front of us."]),
}
EXTRA = ["", "", "", "Hi,", "Hello there.", "Hej!", "Thanks.", "This is my second email.", "Best, Anna",
         "Please help.", "Not happy.", "Great product otherwise."]


# ---------- policy, in code ----------

def decide(intent, o):
    """The house policy. Invented, but shaped like the ones shops publish."""
    big = o["size"] != "parcel"
    if intent == "safety":
        return "escalate-safety"
    if intent == "late":
        return "trace-with-carrier" if o["days_since_dispatch"] > o["promised_days"] + 1 else "send-status"
    if intent == "missing":
        return "explain-split-delivery" if o["second_shipment_on_the_way"] else "send-missing-item"
    if intent == "damaged":
        return "replace-and-claim" if o["days_since_delivery"] <= 7 else "ask-for-photos"
    if intent == "return":
        if o["days_since_delivery"] > 30:
            return "decline-return"
        return "book-home-pickup" if big else "send-return-label"
    if intent == "address":
        return "change-address" if not o["dispatched"] else "ask-carrier-to-redirect"
    return "chase-refund" if o["days_since_return"] > 5 else "send-status"


def case(rng, test):
    intent = rng.choice(list(SAY))
    core = rng.choice(SAY[intent][int(test)])
    before, after = rng.choice(EXTRA), rng.choice(EXTRA)
    arrived = intent in ("missing", "damaged", "return", "refund", "safety")
    o = {"size": rng.choice(["parcel", "parcel", "large"]), "promised_days": rng.choice([3, 4, 5, 6]),
         "dispatched": arrived or intent == "late" or rng.random() < .5,
         "second_shipment_on_the_way": intent == "missing" and rng.random() < .5,
         "days_since_dispatch": 0, "days_since_delivery": 0, "days_since_return": 0}
    if o["dispatched"]:
        o["days_since_dispatch"] = rng.randint(1, 10) if not arrived else rng.randint(5, 50)
    if arrived:
        o["days_since_delivery"] = min(o["days_since_dispatch"] - 1, rng.choice([1, 3, 6, 9, 15, 25, 33, 45]))
    if intent == "refund":
        o["days_since_return"] = rng.randint(1, 12)
    text = " ".join(x for x in (before, core, after) if x)
    return {"text": text, "core": core, "intent": intent, "order": o, "action": decide(intent, o)}


def cases(n, test, seed):
    rng = random.Random(seed)
    return [case(rng, test) for _ in range(n)]


# ---------- two simple ways of reading the message ----------

WORDS = [("safety", r"shock|smoke|burn|melted|hurt|cut her|collapsed|burst|fell off|rauch|stöt|fire"),
         ("refund", r"refund|money|paid back|geld zur|återbetal"),
         ("damaged", r"damag|broken|crack|dent|crush|torn|scratch|smash|bent|beschädigt|trasig"),
         ("missing", r"missing|half of|not in the|forgot|but not|only one|fehlt|saknas"),
         ("address", r"address|street|postcode|adresse|adress|moved|office"),
         ("return", r"return|send it back|changed my mind|wrong size|wrong model|zurückschick|tillbaka|too big|not fit"),
         ("late", r"where|when|late|waiting|tracking|courier|wo bleibt|var är|delivery date")]


def keyword(text):
    return next((i for i, p in WORDS if re.search(p, text.lower())), "late")


def learned(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                      LogisticRegression(C=20, max_iter=2000))
    m.fit([c["text"] for c in train], [c["intent"] for c in train])
    return lambda text: m.predict([text])[0]


def score(read, test):
    seen = {c["core"]: read(c["core"]) == c["intent"] for c in test}  # each distinct wording counts once
    right = [decide(read(c["text"]), c["order"]) == c["action"] for c in test]
    safety = [read(c["text"]) == "safety" for c in test if c["intent"] == "safety"]
    return {"wordings": f"{sum(seen.values())} of {len(seen)}", "action": 100 * sum(right) / len(right),
            "safety": 100 * sum(safety) / len(safety)}


# ---------- data for fine-tuning ----------

ASK = """You read messages sent to an online shop. Name what the customer needs.
Reply with
Need: <late, missing, damaged, return, address, refund or safety>
Use safety whenever a product failed in use or someone could be hurt."""


def export(folder, n_train=700, n_test=140):
    item = lambda c: {"messages": [{"role": "user", "content": f"{ASK}\n\nMessage: {c['text']}"}]}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    train = [{"messages": item(c)["messages"] + [{"role": "assistant", "content": f"Need: {c['intent']}"}]}
             for c in cases(n_train, False, 1)]
    tests = [{"category": "exceptions", **item(c), "answer": f"Need: {c['intent']}",
              "must_include": [f"Need: {c['intent']}"]} for c in cases(n_test, True, 2)]
    from general_questions import GENERAL
    tests += [{"category": "general", "messages": [{"role": "user", "content": q}], "answer": a,
               "must_include": [a]} for q, a in GENERAL]
    for name, rows in (("train", train), ("tests", tests)):
        (folder / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"{folder}/: {len(train)} training examples, {len(tests)} tests")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export:
        return export(Path(__file__).parent / "customer-messages")
    train, test = cases(3000, False, 1), cases(3000, True, 2)
    lines = ["| Method | New wordings understood | Right action | Safety cases caught |", "| --- | --- | --- | --- |"]
    for name, read in (("Keyword rules", keyword), ("Small text classifier", learned(train))):
        s = score(read, test)
        lines.append(f"| {name} | {s['wordings']} | {s['action']:.0f}% | {s['safety']:.0f}% |")
    lines.append("| Fine-tuned language model | not run yet | | |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
