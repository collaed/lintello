"""Exam: problems with computed answers, one idle paper at a time, as evidence for tiers."""
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_steward import ch, ready, runs  # noqa: E402
from intello import exam, llmcall  # noqa: E402


def with_exam(right=None):
    """right: model -> how many answers it gets right; None = no JSON at all."""
    e, right = ready(), right or {}
    e.exam = e.cust.examiner = exam.Examiner(e.cust, e.store)
    for c in e.reg.candidates(e.gate.env):
        e.store.canary.record(c, True)
    other, e.papers = e.worker.caller, []

    async def caller(c, messages, max_tokens):
        if "separate problems" not in str(messages):
            return await other(c, messages, max_tokens)
        e.papers.append(c.model.name)
        n = right.get(c.model.name, 0)
        if n is None:
            return llmcall.CallResult("I think that", 50, 10, {})
        good = {str(i): a for i, (_, a) in enumerate(exam.paper(e.exam.st["seed"]), 1) if i <= n}
        return llmcall.CallResult(json.dumps({"work": "...", "answers": good}), 50, 10, {})
    e.worker.caller = caller
    return e


def sit(e, papers):
    for _ in range(papers):
        e.exam.tick()                                    # asks
        e.run(e.cycle())
        e.exam.tick()                                    # marks
        e.exam.tick()                                    # too soon for the next
        assert e.exam.st["task"] is None
        e.t[0] += exam.GAP_S


def give(e, name, *marks):
    e.exam.st["marks"][name] = [{"at": e.t[0], "mark": m} for m in marks]


def test_with_no_paper_to_give_it_looks_again_after_a_minute_and_not_at_every_pass():
    e = with_exam()
    looks, find = [], e.exam._next
    e.exam._next = lambda now: looks.append(now) or None
    for _ in range(3):
        e.exam.tick()
    assert len(looks) == 1
    e.exam._next = find
    e.t[0] += exam.LOOK_S
    e.exam.tick()
    assert e.exam.st["task"]


def test_a_paper_is_reproducible_and_its_answers_are_right():
    qs = exam.paper("x")
    assert qs == exam.paper("x") != exam.paper("y") and len(qs) == 13
    assert exam.mark(qs, {"answers": {str(i): a for i, (_, a) in enumerate(qs, 1)}}) == 1.0
    assert exam.mark(qs, {"answers": {"1": f" {qs[0][1].upper()} "}}) == round(1 / 13, 2)
    for s in range(30):                                  # the printed program really prints the answer
        q, a = exam.paper(s)[10]
        out = []
        exec(q.split("\n", 1)[1], {"print": lambda *x: out.append(" ".join(map(str, x)))})
        assert out == [a]
        q, a = exam.paper(s)[2]                          # the swaps, replayed from the text
        has = dict(re.findall(r"(\w+) has the (\w+)", q))
        for x, y in re.findall(r"(\w+) and (\w+) swap", q):
            has[x], has[y] = has[y], has[x]
        assert has[re.search(r"What does (\w+) have", q).group(1)] == a


@pytest.mark.parametrize("junk", [None, [], "x", {}, {"answers": None}, {"answers": [1]}, {"answers": {"1": {"a": 1}}}])
def test_a_senseless_answer_gets_nothing(junk):
    assert exam.mark(exam.paper(1), junk) == 0


def test_papers_are_idle_last_in_line_and_one_at_a_time_until_each_model_has_three():
    e = with_exam({"big": 13, "mid": 5, "small": None})
    e.exam.tick()
    e.exam.tick()
    rows = [t for t in e.store.list("cl_custodian") if t["kind"] == "exam"]
    assert [(t["mode"], t["priority"]) for t in rows] == [("idle", 0)]
    e.run(e.cycle())
    e.exam.tick()
    e.t[0] += exam.GAP_S
    sit(e, 14)
    e.exam.tick()
    assert e.exam.st["task"] is None                     # all done
    r = e.cust.report()["exam"]["marks"]
    assert {m: x["papers"] for m, x in r.items()} == dict.fromkeys(("big", "mid", "small", "nova-8b", "vega-70b"), 3)
    asked = len(e.papers)
    assert r["big"] == {"exam": 1.0, "papers": 3} and r["mid"]["exam"] == 0.38 and r["small"]["exam"] == 0.0
    e.t[0] += 31 * 86400
    sit(e, 1)
    assert len(e.papers) > asked                         # one more a month later


def test_a_paper_that_found_no_quota_is_not_marked():
    e = with_exam()
    e.exam.tick()
    name = e.exam.st["model"]
    e.t[0] += 4 * 3600
    e.store.expire_due()
    e.exam.tick()
    assert e.exam.st["marks"] == {} and e.exam.st["task"] is None
    e.t[0] += exam.GAP_S
    e.exam.tick()
    assert e.exam.st["model"] != name


def test_a_model_without_idle_budget_is_not_examined_now():
    e = with_exam()
    for c in e.reg.candidates(e.gate.env):
        if c.model.name != "mid":
            e.gate.hold(c, e.t[0] + 86400)
    e.exam.tick()
    assert e.exam.st["model"] == "mid"


def test_a_model_becomes_large_only_when_it_does_as_well_as_the_chosen_large_ones():
    e = with_exam()
    runs(e, "vega-70b", 25)
    apply = lambda: e.steward.apply(ch("raise", "vega-70b"), "big", e.t[0])[0]
    give(e, "vega-70b", 0.6, 0.6, 0.6)
    assert not apply()["applied"]                        # no bar yet: only one large model
    from dataclasses import replace
    for n, m in (("big2", 0.5), ("big3", 0.7)):
        e.reg.models[n] = replace(e.reg.models["big"], name=n)
        e.cust.curated.add(n)
        give(e, n, m, m, m)
    give(e, "big", 0.4, 0.4, 0.4)
    assert e.exam.bar() == 0.5
    give(e, "vega-70b", 0.6, 0.6)
    assert not apply()["applied"]                        # two papers are too few
    give(e, "vega-70b", 0.4, 0.5, 0.4)
    assert not apply()["applied"]
    give(e, "vega-70b", 0.6, 0.5, 0.6)
    d = apply()
    assert d["applied"] and d["figures"]["exam"] == 0.57 and e.reg.models["vega-70b"].tier == "large"
    give(e, "nova-8b", 1.0, 1.0, 1.0)
    assert not e.steward.apply(ch("raise", "nova-8b"), "big", e.t[0])[0]["applied"]      # clever, but no work done yet


def test_a_slip_in_the_working_does_not_hide_the_answers():
    """Seen live: an unescaped quote in a long "work" text made the whole answer invalid JSON, marked 0."""
    qs = exam.paper(1)
    good = json.dumps({str(i): a for i, (_, a) in enumerate(qs, 1)})
    assert exam.mark(qs, exam.read('```json\n{"work": "1: he said "coin", so\nthe "answers": {} come last", "answers": ' + good + '}\n```')) == 1.0
    for junk in (None, "", "I think that", '{"work": "...", "answers": {"1": }}', '{"answers": {"1": "coin"'):
        assert exam.read(junk) == {}
    e = with_exam({"big": 13})
    e.exam.tick()
    with e.store._db() as c:
        assert json.loads(c.execute("SELECT output FROM tasks WHERE kind='exam'").fetchone()["output"])["format"] == "text"


def test_a_model_that_keeps_refusing_holds_up_the_others_for_an_hour_at_most():
    """Seen live: papers go one at a time, and a paper for a model that always answered 429 blocked the rest for hours."""
    e = with_exam({"big": 13, "mid": 5})
    e.exam.tick()
    first = e.exam.st["model"]
    e.gate.hold(next(c for c in e.reg.candidates(e.gate.env) if c.model.name == first), e.t[0] + 86400, "429")
    e.t[0] += 3601
    e.store.expire_due()
    e.exam.tick()
    assert e.exam.st["task"] is None and first in e.exam.st["skip"]
    e.t[0] += exam.GAP_S
    e.exam.tick()
    assert e.exam.st["task"] and e.exam.st["model"] != first
