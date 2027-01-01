"""Exam: problems with one right answer, computed here, so that a model's ability is measured and not guessed.

Client scores say that an answer was usable; a listing says how large a model is. Neither tells whether it can think.
A paper has 13 small problems of rising difficulty, new ones every time, and is given to one model at a time as an idle
task of the lowest priority, at most four an hour. Three papers a model, then one a month. The marks are evidence for the steward and are
shown in GET /models/changes; the matcher does not use them.
"""
import itertools
import json
import random
import re
from datetime import date, timedelta

from .log import log
from .tasks import TaskError, iso

CLIENT, KIND = "custodian", "exam"
PAPERS, REFRESH_S, SKIP_S = 3, 30 * 86400, 86400
TOKENS = 6000                # what a paper may take
LOOK_S = 60                  # when no model can take a paper now: asking about all of them at every pass is costly
GAP_S = 900                  # between papers: a paper can hold a slot for minutes
NAMES = "Ana Bo Cy Dee Eli Fay Gus Hal".split()
THINGS = ["key", "map", "coin", "ring", "lamp", "book"]


def swaps(r, n, k):
    p = r.sample(NAMES, n)
    has = dict(zip(p, r.sample(THINGS, n)))
    start, steps = ", ".join(f"{a} has the {b}" for a, b in has.items()), []
    for _ in range(k):
        a, b = r.sample(p, 2)
        has[a], has[b] = has[b], has[a]
        steps.append(f"{a} and {b} swap")
    who = r.choice(p)
    return f"At first {start}. Then, in this order: {'; '.join(steps)}. What does {who} have at the end? (one word)", has[who]


def order(r, n):
    while True:
        p, clues = r.sample(NAMES, n), []
        for a, b in itertools.permutations(p, 2):
            i, j = p.index(a), p.index(b)
            if i < j:
                clues.append((f"{a} stands somewhere left of {b}", lambda q, a=a, b=b: q.index(a) < q.index(b)))
            if abs(i - j) == 2:
                clues.append((f"exactly one person stands between {a} and {b}", lambda q, a=a, b=b: abs(q.index(a) - q.index(b)) == 2))
            if abs(i - j) > 1:
                clues.append((f"{a} and {b} are not neighbours", lambda q, a=a, b=b: abs(q.index(a) - q.index(b)) > 1))
        r.shuffle(clues)
        left, used = list(itertools.permutations(p)), []
        for text, holds in clues:
            fewer = [q for q in left if holds(q)]
            if len(fewer) < len(left):
                left = fewer
                used.append(text)
        if len(left) == 1 and len(used) <= 9:
            k = r.randrange(n)
            return f"{n} people stand in a row: {', '.join(sorted(p))}. {'; '.join(used)}. Who is number {k + 1} from the left?", left[0][k]


def table(r, n):
    rows = [(date(2025, r.randint(1, 6), r.randint(1, 28)), r.choice(["bolt", "nut", "screw", "washer"]), r.randint(1, 90)) for _ in range(n)]
    item, month = r.choice(rows)[1], r.randint(2, 4)
    total = sum(-q if q % 10 == 0 else q for d, i, q in rows if i == item and d.month >= month)
    return ("Table: " + " | ".join(f"{d} {i} {q}" for d, i, q in rows) + f". Take the {item} rows from month {month} of 2025 or "
            "later. Add up their quantities, but subtract instead of add a quantity that ends in 0. Result? (integer)"), total


def dates(r):
    a, n = date(r.randint(2019, 2027), r.randint(1, 12), r.randint(1, 28)), r.randint(150, 900)
    b = a + timedelta(n)
    return f"Which date is {n} days after {a}, and which weekday is it? Answer like 2024-05-06 Monday.", f"{b} {b:%A}"


def liars(r, n):
    while True:
        p, said = r.sample(NAMES, n), []
        for a in p:
            b, c = r.sample([x for x in p if x != a], 2)
            said.append((a, *r.choice([
                (f"{b} is a liar", lambda w, b=b: not w[b]),
                (f"{b} and {c} are of the same kind", lambda w, b=b, c=c: w[b] == w[c]),
                (f"{b} is truthful or {c} is a liar", lambda w, b=b, c=c: w[b] or not w[c])])))
        worlds = [dict(zip(p, v)) for v in itertools.product([False, True], repeat=n)]
        fit = [w for w in worlds if all(holds(w) == w[a] for a, _, holds in said)]
        if len(fit) == 1:
            return ("Each person always tells the truth or always lies. " + " ".join(f'{a} says: "{t}".' for a, t, _ in said)
                    + " Who are the liars? (names in alphabetical order separated by a space, or none)"), \
                " ".join(sorted(a for a in p if not fit[0][a])) or "none"


def trace(r):
    a, b, c, n = r.randint(3, 19), r.randint(2, 9), r.randint(5, 13), r.randint(7, 11)
    x, y, out = a, b, []
    for _ in range(n):
        x, y = (x * 3 + y) % 101, (y + x) % 37
        if x % 2 == 0:
            out.append(x - y)
        elif y > c:
            out = out[1:] + [y]
    return (f"What does this Python program print?\nx, y, out = {a}, {b}, []\nfor i in range({n}):\n    x, y = (x * 3 + y) % 101, "
            f"(y + x) % 37\n    if x % 2 == 0:\n        out.append(x - y)\n    elif y > {c}:\n        out = out[1:] + [y]\n"
            "print(sum(out), len(out))"), f"{sum(out)} {len(out)}"


def rules(r, n):
    people = [(f"P{i}", r.randint(10, 80), r.choice(["yes", "no"]), r.randint(0, 6), r.choice("ABC")) for i in range(1, n + 1)]

    def gets(age, member, visits, zone):
        if zone == "C":
            return age >= 60 and visits < 3
        if member == "yes":
            return visits >= 2 or age < 18
        return visits >= 4 and not (zone == "B" and age > 50)
    return ("Visitors (id age member visits zone): " + "; ".join(" ".join(map(str, p)) for p in people) + ". A discount goes to: "
            "in zone C, only visitors of 60 or older with fewer than 3 visits. Elsewhere, members with at least 2 visits or "
            "younger than 18; non-members with at least 4 visits, except those over 50 in zone B. How many visitors get the "
            "discount? (integer)"), sum(gets(*p[1:]) for p in people)


PAPER = [(swaps, (3, 3)), (swaps, (4, 6)), (swaps, (5, 12)), (order, (4,)), (order, (5,)), (table, (8,)), (table, (20,)), (dates, ()),
         (liars, (3,)), (liars, (4,)), (trace, ()), (rules, (5,)), (rules, (12,))]


def paper(seed) -> list:
    """[(question, answer)]; the same seed gives the same paper, so only the seed has to be kept."""
    r = random.Random(seed)
    return [make(r, *args) for make, args in PAPER]


def prompt(qs: list) -> str:
    return ('Solve these separate problems. Reply with only a JSON object with two keys. "work": a string in which you first '
            'solve every problem step by step, briefly. "answers": an object with the problem number as key and the short final '
            'answer as value, for example {"work": "1: ... 2: ...", "answers": {"1": "coin", "2": "17"}}.\n\n'
            + "\n\n".join(f"{i}. {q}" for i, (q, _) in enumerate(qs, 1)))


def read(text) -> dict:
    """The answers from a reply. A slip in the long "work" text (a quote that is not escaped) must not cost the paper."""
    for found in reversed(re.findall(r'"answers"\s*:\s*(\{[^{}]*\})', text or "")):
        try:
            return {"answers": json.loads(found)}
        except ValueError:
            pass
    return {}


def mark(qs: list, answer) -> float:
    given = answer.get("answers") if isinstance(answer, dict) else None
    given = given if isinstance(given, dict) else {}
    norm = lambda x: " ".join(str(x).lower().replace(",", " ").split())
    return round(sum(norm(a) == norm(given.get(str(i), "")) for i, (_, a) in enumerate(qs, 1)) / len(qs), 2)


class Examiner:
    def __init__(self, custodian, store):
        self.cu, self.store = custodian, store
        self.st = {"task": None, "model": None, "seed": None, "next": 0, "marks": {}, "skip": {}, **custodian.st.get("exam", {})}
        custodian.st["exam"] = self.st

    def result(self, name: str) -> dict:
        """{"exam": mean mark, "papers": n} of the last papers, or nothing."""
        m = [x["mark"] for x in self.st["marks"].get(name, [])]
        return {"exam": round(sum(m) / len(m), 2), "papers": len(m)} if m else {}

    def bar(self) -> float | None:
        """What a model must reach to be called large: the median of the large models that a person chose."""
        r = sorted(x["exam"] for n in self.cu.curated if self.cu.reg.models[n].tier == "large"
                   for x in [self.result(n)] if x.get("papers", 0) >= PAPERS)
        return r[len(r) // 2] if len(r) >= 3 else None

    def _next(self, now: float) -> str | None:
        reg, due = self.cu.reg, []
        for name in {c.model.name for c in reg.candidates(self.cu.gate.env)
                     if c.model.kind == "llm" and not c.model.paid and not self.cu.canary.blocked(c)
                     and self.cu.gate.check(c, TOKENS, "idle", now).allowed}:
            m = self.st["marks"].get(name, [])
            if now - self.st["skip"].get(name, 0) >= SKIP_S and (len(m) < PAPERS or now - m[-1]["at"] >= REFRESH_S):
                due.append((len(m) >= PAPERS, len(m), reg.models[name].tier != "large", name))
        return min(due)[3] if due else None        # fewest papers first, large models first: they set the bar

    def tick(self):
        now, client = self.cu.gate.clock(), self.store.ensure_client(CLIENT)
        if self.st["task"]:
            t, name = self.store.get(client["client_id"], self.st["task"]), self.st["model"]
            if t and t["status"] in ("queued", "running"):
                return
            if t and t["status"] == "done":
                got = mark(paper(self.st["seed"]), read((t["result"] or {}).get("text")))
                self.st["marks"][name] = (self.st["marks"].get(name, []) + [{"at": now, "mark": got}])[-PAPERS:]
                log.info("exam: %s %.2f", name, got)
            else:                                  # not the model's fault, for example no quota left today
                self.st["skip"][name] = now
            self.st.update(task=None, next=now + GAP_S)
        elif now >= self.st["next"]:
            if not (name := self._next(now)):
                self.st["next"] = now + LOOK_S
                return
            seed = f"{name}/{now}"
            try:
                _, t = self.store.submit(client, {
                    "kind": KIND, "prompt": prompt(paper(seed)), "models": [name], "mode": "idle", "priority": 0, "max_attempts": 1,
                    "output": {"format": "text", "max_tokens": 6000}, "expires_at": iso(now + 3600)})
                self.st.update(task=t["task_id"], model=name, seed=seed)
            except TaskError:                      # for example a context window that is too small
                self.st["skip"][name] = now
        else:
            return
        self.cu.save()

    def report(self) -> dict:
        r = {n: self.result(n) for n in self.st["marks"] if n in self.cu.reg.models}
        return {"bar_for_large": self.bar(), "now": self.st["model"] if self.st["task"] else None,
                "marks": dict(sorted(r.items(), key=lambda x: -x[1]["exam"]))}
