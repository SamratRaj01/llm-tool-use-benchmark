"""Build questions/arithmetic.json and questions/reasoning.json. Rerunning gives identical files.

    python questions/build.py

Arithmetic answers are exact (Fraction). Each logic puzzle is brute-forced to prove it has one answer.
"""

from __future__ import annotations

import json
import random
import re
from fractions import Fraction
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).parent


# ---------- arithmetic: 5 levels x 4 ----------

def exact(expression: str) -> str:
    value = eval(re.sub(r"\d+(?:\.\d+)?", r"Fraction('\g<0>')", expression), {"Fraction": Fraction})
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def arithmetic() -> list[dict]:
    rng = random.Random(7)
    n = lambda digits: rng.randint(10 ** (digits - 1) + 1, 10 ** digits - 1)  # noqa: E731
    dec = lambda digits: f"{n(digits)}.{rng.randint(1, 9)}{rng.randint(1, 9)}"  # noqa: E731
    levels = [
        lambda: f"{n(2)} * {n(2)}",
        lambda: f"{n(3)} * {n(2)} + {n(3)}",
        lambda: f"{n(3)} * {n(3)} - {n(4)}",
        lambda: f"{n(4)} * {n(4)}",
        lambda: f"({n(5)} + {n(4)}) * {dec(2)} - {n(5)}",
    ]
    exprs = [(lvl, make()) for lvl, make in enumerate(levels, 1) for _ in range(4)]
    return [{"id": f"a{i:02}", "category": "arithmetic", "level": lvl, "prompt": f"What is {e}?",
             "type": "number", "answers": [exact(e)]} for i, (lvl, e) in enumerate(exprs, 1)]


# ---------- reasoning ----------

def order(names: str, text: str, ask: str, position: int, rule) -> dict:
    """Puzzle about an order. rule(p) gets {name: position}, 1 = first."""
    names = names.split()
    found = {o[position - 1] for o in permutations(names)
             if rule({x: i for i, x in enumerate(o, 1)})}
    assert len(found) == 1, (text, found)
    return {"prompt": f"{text} {ask}", "answers": [found.pop()], "choices": names}


def match(names: str, things: str, text: str, ask: str, target: str, rule) -> dict:
    """Each person has one thing. rule(h) gets {name: thing}; target is a name (asks thing) or a thing."""
    names, things = names.split(), things.split()
    found = set()
    for perm in permutations(things):
        h = dict(zip(names, perm))
        if rule(h):
            found.add(h[target] if target in h else next(k for k, v in h.items() if v == target))
    assert len(found) == 1, (text, found)
    return {"prompt": f"{text} {ask}", "answers": [found.pop()], "choices": things if target in names else names}


def culprit(names: str, text: str, ask: str, statements, true_count: int) -> dict:
    """One person did it and exactly true_count statements are true. Each statement gets the culprit's name."""
    names = names.split()
    found = {c for c in names if sum(s(c) for s in statements) == true_count}
    assert len(found) == 1, (text, found)
    return {"prompt": f"{text} {ask}", "answers": [found.pop()], "choices": names}


def reasoning() -> list[dict]:
    puzzles = [
        order("Anna Ben Carla David", "Anna, Ben, Carla and David ran a race with no ties. Carla finished before Ben. David finished after Ben. Anna finished before Carla.",
              "Who finished third?", 3, lambda p: p["Carla"] < p["Ben"] < p["David"] and p["Anna"] < p["Carla"]),
        order("Emma Frank Grace Henry Iris", "Five people stand in a queue: Emma, Frank, Grace, Henry and Iris. Grace is first. Iris is directly behind Emma. Henry is somewhere behind Iris. Frank is last.",
              "Who is second in the queue?", 2, lambda p: p["Grace"] == 1 and p["Iris"] == p["Emma"] + 1 and p["Henry"] > p["Iris"] and p["Frank"] == 5),
        order("Jack Kate Leo Mia Nora", "Jack, Kate, Leo, Mia and Nora are ranked by height, all different. Mia is taller than Jack but shorter than Leo. Kate is shorter than Jack. Nora is taller than Leo.",
              "Who is in the middle of the ranking?", 3, lambda p: p["Leo"] < p["Mia"] < p["Jack"] < p["Kate"] and p["Nora"] < p["Leo"]),
        order("red blue green yellow", "Four books stand side by side on a shelf: red, blue, green and yellow. The red book is immediately left of the blue book. The green book is at the far right. The yellow book is not next to the green book.",
              "Which book is at the far left?", 1, lambda p: p["red"] + 1 == p["blue"] and p["green"] == 4 and abs(p["yellow"] - p["green"]) != 1),
        order("Omar Paula Quinn Rosa Sam", "Omar, Paula, Quinn, Rosa and Sam each gave one talk, one after another. Paula spoke immediately after Sam. Rosa spoke before Sam. Omar spoke last. Quinn spoke first.",
              "Who spoke third?", 3, lambda p: p["Paula"] == p["Sam"] + 1 and p["Rosa"] < p["Sam"] and p["Omar"] == 5 and p["Quinn"] == 1),
        order("Tom Uma Vera Will Xena", "Tom, Uma, Vera, Will and Xena sit in a row of five seats. Vera is in the middle seat. Tom is immediately left of Uma. Will is immediately right of Vera.",
              "Who sits in the rightmost seat?", 5, lambda p: p["Vera"] == 3 and p["Uma"] == p["Tom"] + 1 and p["Will"] == 4),
        order("Amy Bob Cleo Dan Eve Finn", "Six runners, Amy, Bob, Cleo, Dan, Eve and Finn, finished a race with no ties. Dan finished immediately before Amy. Cleo finished second. Finn finished after Amy. Bob finished before Cleo. Eve finished last.",
              "Who finished fourth?", 4, lambda p: p["Dan"] + 1 == p["Amy"] and p["Cleo"] == 2 and p["Finn"] > p["Amy"] and p["Bob"] < p["Cleo"] and p["Eve"] == 6),
        order("Gina Hugo Ivy Jonas Kira Liam", "Gina, Hugo, Ivy, Jonas, Kira and Liam live on floors 1 to 6, one per floor, with floor 1 at the bottom. Ivy lives on floor 4. Hugo lives directly below Ivy. Gina lives above Ivy. Kira lives directly above Gina. Liam lives lower than Jonas.",
              "Who lives on floor 2?", 2, lambda p: p["Ivy"] == 4 and p["Hugo"] == 3 and p["Gina"] > 4 and p["Kira"] == p["Gina"] + 1 and p["Liam"] < p["Jonas"]),
        match("Alice Boris Chloe", "cat dog parrot", "Alice, Boris and Chloe each own a different pet: a cat, a dog or a parrot. Alice does not own the cat. Boris owns the parrot.",
              "Which pet does Alice own?", "Alice", lambda h: h["Alice"] != "cat" and h["Boris"] == "parrot"),
        match("Dina Eli Faye Gus", "tea coffee juice water", "Dina, Eli, Faye and Gus each ordered a different drink: tea, coffee, juice or water. Dina did not order tea or coffee. Eli ordered juice. Gus did not order coffee.",
              "Who ordered coffee?", "coffee", lambda h: h["Dina"] not in ("tea", "coffee") and h["Eli"] == "juice" and h["Gus"] != "coffee"),
        match("Hana Igor Jade Karl", "red blue green white", "Hana, Igor, Jade and Karl each drive a car of a different colour: red, blue, green or white. Hana's car is neither red nor blue. Igor's car is neither green nor red. Jade's car is white. Karl's car is not blue.",
              "What colour is Karl's car?", "Karl", lambda h: h["Hana"] not in ("red", "blue") and h["Igor"] not in ("green", "red") and h["Jade"] == "white" and h["Karl"] != "blue"),
        match("Lena Max Nina Otto", "piano violin drums flute", "Lena, Max, Nina and Otto each play a different instrument: piano, violin, drums or flute. Max plays neither the piano nor the flute. Nina plays the violin. Lena does not play the piano.",
              "Who plays the piano?", "piano", lambda h: h["Max"] not in ("piano", "flute") and h["Nina"] == "violin" and h["Lena"] != "piano"),
        match("Petra Ravi Sofia Theo", "Monday Tuesday Wednesday Thursday", "Petra, Ravi, Sofia and Theo each work exactly one day, all different, from Monday to Thursday. Petra works the day after Ravi. Sofia works on Thursday. Theo does not work on Wednesday.",
              "On which day does Petra work?", "Petra", lambda h: (d := ["Monday", "Tuesday", "Wednesday", "Thursday"]).index(h["Petra"]) == d.index(h["Ravi"]) + 1 and h["Sofia"] == "Thursday" and h["Theo"] != "Wednesday"),
        match("Ursula Victor Wendy Yusuf Zoe", "Paris Rome Oslo Cairo Lima", "Ursula, Victor, Wendy, Yusuf and Zoe each visited a different city: Paris, Rome, Oslo, Cairo or Lima. Ursula visited Oslo. Victor visited neither Paris nor Rome. Wendy visited Lima. Zoe did not visit Rome.",
              "Who visited Rome?", "Rome", lambda h: h["Ursula"] == "Oslo" and h["Victor"] not in ("Paris", "Rome") and h["Wendy"] == "Lima" and h["Zoe"] != "Rome"),
        culprit("Adam Bella Carl", "One of Adam, Bella and Carl broke a vase. Adam says: 'Bella did it.' Bella says: 'I did not do it.' Carl says: 'I did not do it.' Exactly one of the three statements is true.",
                "Who broke the vase?", [lambda c: c == "Bella", lambda c: c != "Bella", lambda c: c != "Carl"], 1),
        culprit("Dora Evan Fiona", "One of Dora, Evan and Fiona ate the cake. Dora says: 'Evan ate it.' Evan says: 'Fiona ate it.' Fiona says: 'I did not eat it.' Exactly two of the three statements are true.",
                "Who ate the cake?", [lambda c: c == "Evan", lambda c: c == "Fiona", lambda c: c != "Fiona"], 2),
        culprit("Greg Holly Ian Julia", "One of Greg, Holly, Ian and Julia took the key. Greg says: 'It was Holly.' Holly says: 'It was Julia.' Ian says: 'It was not me.' Julia says: 'Holly is lying.' Exactly one of the four statements is true.",
                "Who took the key?", [lambda c: c == "Holly", lambda c: c == "Julia", lambda c: c != "Ian", lambda c: c != "Julia"], 1),
        culprit("Kevin Laura Mark Nadia", "One of Kevin, Laura, Mark and Nadia left the door open. Kevin says: 'It was Laura or Mark.' Laura says: 'It was Nadia.' Mark says: 'It was not me.' Nadia says: 'It was not me.' Exactly one of the four statements is false.",
                "Who left the door open?", [lambda c: c in ("Laura", "Mark"), lambda c: c == "Nadia", lambda c: c != "Mark", lambda c: c != "Nadia"], 3),
        culprit("gold silver bronze", "A prize is hidden in one of three boxes: gold, silver or bronze. The gold box says: 'The prize is in this box.' The silver box says: 'The prize is not in this box.' The bronze box says: 'The prize is not in the gold box.' Exactly one of the three labels is true.",
                "Which box holds the prize?", [lambda c: c == "gold", lambda c: c != "silver", lambda c: c != "gold"], 1),
        culprit("Oscar Pia Rita Stan", "One of Oscar, Pia, Rita and Stan won a raffle. Oscar says: 'Pia won.' Pia says: 'Rita won.' Rita says: 'Pia is lying.' Stan says: 'I did not win.' Exactly one of the four statements is true.",
                "Who won the raffle?", [lambda c: c == "Pia", lambda c: c == "Rita", lambda c: c != "Rita", lambda c: c != "Stan"], 1),
    ]
    return [{"id": f"r{i:02}", "category": "reasoning", "type": "text", **p} for i, p in enumerate(puzzles, 1)]


if __name__ == "__main__":
    for name, items in (("arithmetic", arithmetic()), ("reasoning", reasoning())):
        assert len(items) == 20, (name, len(items))
        (HERE / f"{name}.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
        print(name, [q["answers"][0] for q in items])
