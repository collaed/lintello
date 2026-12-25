"""Steward: a strong model proposes, the code decides on evidence."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_custodian import make, rec, entry, readme  # noqa: E402
from intello import custodian as cu, llmcall, registry, steward  # noqa: E402

ADDED = [rec("p1", "org/nova-8b"), rec("p1", "org/vega-70b")]          # guessed: lite and medium


def ready(answer=None, per_day=3):
    e = make(ADDED)
    e.asked = []
    good = e.worker.caller

    async def caller(c, messages, max_tokens):
        if "changes" not in str(messages):                               # a canary
            return await good(c, messages, max_tokens)
        e.asked.append((c.model.name, messages))
        return llmcall.CallResult(json.dumps(answer or {"changes": [], "advice": []}), 50, 10, {})
    e.worker.caller = caller
    e.cust.steward = e.steward = steward.Steward(e.cust, e.store, e.perf, per_day)
    e.run(e.cust.run())
    return e


def runs(e, model, n, outcome="ok", score=None):
    for i in range(n):
        e.perf.record(model, 500, outcome, 2.0, 100, f"{model}-{outcome}-{i}", "write")
        if score is not None:
            e.perf.feedback(f"{model}-{outcome}-{i}", score)


def ch(action, model):
    return {"changes": [{"action": action, "model": model, "reason": "r"}], "advice": []}


def test_it_asks_a_large_free_model_and_remembers_the_answer():
    e = ready({"changes": [], "advice": ["Account a2 is never used."]})
    e.steward.tick()
    e.run(e.cycle())
    e.steward.tick()
    assert [m for m, _ in e.asked] == ["big"]
    assert e.cust.report()["steward"]["advice"][0]["text"] == "Account a2 is never used."
    row = e.store.list("cl_custodian")[0]
    assert (row["mode"], row["kind"]) == ("idle", "steward")
    e.t[0] += 86400 / 3 - 60
    e.steward.tick()
    assert len(e.store.list("cl_custodian")) == 1
    e.t[0] += 120
    e.steward.tick()
    e.run(e.cycle())
    assert len(e.asked) == 2 and "Account a2 is never used." in str(e.asked[1])         # its own memory
    assert json.load(open(e.path))["steward"]["advice"]


def test_a_proven_model_is_raised_one_step_and_stays_so_after_a_restart():
    e = ready()
    runs(e, "nova-8b", 25, score=0.95)
    d = e.steward.apply(ch("raise", "nova-8b"), "big", e.t[0])
    assert d[0]["applied"] and d[0]["figures"]["runs"] == 25 and e.reg.models["nova-8b"].tier == "medium"
    assert not e.steward.apply(ch("raise", "nova-8b"), "big", e.t[0])[0]["applied"]      # never to large
    e.cust.save()
    reg = registry.Registry({n: m for n, m in e.reg.models.items() if n not in e.cust.st["added"]}, e.reg.accounts, e.reg.providers)
    cu.Custodian(reg, e.gate, e.store.canary, e.path)
    assert reg.models["nova-8b"].tier == "medium"


@pytest.mark.parametrize("action,model", [("raise", "nova-8b"), ("lower", "vega-70b"), ("drop", "vega-70b"), ("drop", "big"),
                                          ("lower", "big"), ("raise", "small"), ("buy", "nova-8b"), ("raise", "no-such"), ("raise", None)])
def test_a_change_without_evidence_or_outside_its_own_models_is_refused(action, model):
    e = ready()
    before = {n: m.tier for n, m in e.reg.models.items()}
    d = e.steward.apply(ch(action, model), "big", e.t[0])
    assert d[0]["applied"] is False and d[0]["refused"] and {n: m.tier for n, m in e.reg.models.items()} == before


def test_a_failing_model_is_lowered_or_dropped():
    e = ready()
    runs(e, "vega-70b", 6)
    runs(e, "vega-70b", 6, "invalid_output")
    assert e.steward.apply(ch("lower", "vega-70b"), "big", e.t[0])[0]["applied"] and e.reg.models["vega-70b"].tier == "lite"
    runs(e, "vega-70b", 9, "empty")
    assert e.steward.apply(ch("drop", "vega-70b"), "big", e.t[0])[0]["applied"]
    assert "vega-70b" not in e.reg.models and "p1/org/vega-70b" in e.cust.st["rejected"]


@pytest.mark.parametrize("junk", [None, [], "x", {"changes": "x", "advice": 3}, {"changes": [1, {"action": ["raise"]}], "advice": [{}]}])
def test_a_senseless_answer_changes_nothing(junk):
    e = ready()
    assert not any(d["applied"] for d in e.steward.apply(junk, "big", e.t[0]))
    assert not e.steward.st["advice"]


def test_the_question_has_figures_and_unused_providers_but_no_client_text():
    e = ready()
    e.submit(prompt="Secret-client-prompt", input={"text": "private words"})
    e.readme = readme(entry("Gamma", "https://api.gamma.example/v1"))
    e.run(e.cust.run())
    runs(e, "nova-8b", 3)
    q = e.steward.digest(e.t[0])
    m = {x["name"]: x for x in q["models"]}
    assert m["nova-8b"]["yours"] and m["nova-8b"]["runs"] == 3 and not m["big"]["yours"] and "Gamma" in q["public_list"]
    assert "Secret" not in json.dumps(q) and "private" not in json.dumps(q)


def test_the_workers_regular_check_asks_the_question():
    e = ready()
    e.run(e.cust.run_if_due())
    assert len(e.store.list("cl_custodian")) == 1


def test_an_overloaded_provider_is_not_held_against_the_model():
    """Seen live: a model with a mean score of 0.98 was lowered because Google answered 503 for it."""
    e = ready()
    runs(e, "vega-70b", 12, score=0.98)
    runs(e, "vega-70b", 30, "server")
    runs(e, "vega-70b", 10, "timeout")
    for action in ("lower", "drop"):
        d = e.steward.apply(ch(action, "vega-70b"), "big", e.t[0])[0]
        assert d["refused"] == "not enough evidence"
        assert (d["figures"]["runs"], d["figures"]["no_answer"], d["figures"]["success_rate"]) == (12, 40, 1.0)


@pytest.mark.parametrize("answer,score", [
    (ch("raise", "nova-8b"), 0.0),                               # against the evidence it was shown
    ({"changes": [], "advice": ["Look at a2."]}, None),          # nothing to measure
    ({"hello": 1}, 0.0)])
def test_its_own_answers_are_scored_so_that_the_best_model_gets_the_job(answer, score):
    e = ready(answer)
    e.steward.tick()
    e.run(e.cycle())
    tid = e.steward.st["task"]
    e.steward.tick()
    assert e.perf.task_runs(tid)[-1]["score"] == score


def test_it_can_be_switched_off():
    e = ready(per_day=0)
    e.steward.tick()
    assert e.store.list("cl_custodian") == []
