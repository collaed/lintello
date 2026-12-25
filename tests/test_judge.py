"""Judge: a sample of the answers is marked by a strong model, and the marks decide who goes first."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_policies import ENV3, REG3, _model, err  # noqa: E402
from test_tasks import Env, T0  # noqa: E402
from intello import judge, llmcall, registry  # noqa: E402

REG = {**REG3, "models": {**REG3["models"], "big2": _model("p3", "a3", "large")}}


def make(mark=4, draw=0.0):
    e = Env(env=ENV3, reg=REG)
    e.asked = []

    async def caller(c, messages, max_tokens):
        if "You mark the work" in str(messages):
            e.asked.append((c.model.name, messages[-1]["content"]))
            return llmcall.CallResult(json.dumps({"flaws": "none", "mark": mark}), 50, 10, {})
        return llmcall.CallResult("An answer.", 50, 10, {})
    e.worker.caller = caller
    e.worker.judge = judge.Judge(e.store, e.perf, rng=lambda: draw)
    return e


def judged(e, tid):
    return e.perf.task_runs(tid)[-1]["judged"]


def test_a_sampled_answer_is_marked_and_the_clients_own_score_is_untouched():
    e = make()
    _, t = e.submit(judge={"sample": 0.1, "criteria": "Are the main points there?"}, models=["small"], kind="write", system="Be brief.")
    e.run(e.cycle())
    e.perf.feedback(t["task_id"], 0.97)
    e.run(e.cycle())
    model, text = e.asked[0]
    assert model in ("big", "big2") and all(x in text for x in ("Summarize.", "hello", "Be brief.", "An answer.", "main points"))
    assert judged(e, t["task_id"]) == 0.75 and e.perf.task_runs(t["task_id"])[-1]["score"] == 0.97
    q = [x for x in e.store.list("cl_custodian")][0]
    assert (q["mode"], q["priority"]) == ("idle", 0)
    assert len(e.asked) == 1                              # a mark is not itself marked
    assert e.perf.by_kind("small")["write"]["judged"] == {"mean": 0.75, "n": 1}


def test_nothing_is_marked_without_the_wish_or_outside_the_sample():
    e = make(draw=0.5)
    e.submit(kind="write")
    e.submit(judge={"sample": 0.1}, key="b")
    e.run(e.cycle())
    e.run(e.cycle())
    assert e.asked == []


def test_the_author_is_not_the_judge_and_the_clients_rules_hold():
    e = make()
    e.submit(judge={"sample": 1}, models=["big"])
    e.run(e.cycle())
    e.run(e.cycle())
    assert [m for m, _ in e.asked] == ["big2"]
    e = make()
    e.submit(judge={"sample": 1}, exclude_providers=["p3"], models=["small"])      # both judges are at p3
    e.run(e.cycle())
    e.run(e.cycle())
    assert e.asked == [] and e.store.list("cl_custodian") == []


@pytest.mark.parametrize("bad", ["yes", 1, {}, {"sample": 0}, {"sample": 2}, {"sample": "x"}, {"sample": True}, {"sample": 0.1, "criteria": 3}])
def test_a_wrong_judge_field_is_refused(bad):
    assert err(make(), judge=bad).status == 422


def test_the_wish_is_not_part_of_the_payload_and_a_senseless_mark_is_ignored():
    e = make(mark="great")
    _, a = e.submit(key="k", judge={"sample": 1})
    s, b = e.submit(key="k")
    assert s == 200 and a["task_id"] == b["task_id"]
    e.run(e.cycle())
    e.run(e.cycle())
    assert len(e.asked) >= 1 and judged(e, a["task_id"]) is None


def fill(e, model, n, mark=None, score=0.97):
    for i in range(n):
        t = f"{model}{i}"
        e.perf.record(model, 1000, "ok", 1.0, 10, t, "write")
        e.perf.feedback(t, score)
        if mark is not None:
            e.perf.judge(t, mark)


def test_marks_rank_models_that_the_clients_score_cannot_tell_apart():
    e = make()
    fill(e, "small", 20, 0.61)
    fill(e, "mid", 20, 0.85)
    fill(e, "big", 20)                                    # never marked: counts as average
    f = {m: e.perf.fitness(m, "write") for m in ("small", "mid", "big")}
    assert f["mid"] == pytest.approx(0.97) and f["small"] < f["big"] < f["mid"] and f["small"] > 0.5
    _, t = e.submit(kind="write", mode="normal")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"


def test_a_handful_of_marks_changes_nothing_yet():
    e = make()
    fill(e, "small", 20)
    fill(e, "mid", 20)
    for i in range(4):
        e.perf.judge(f"small{i}", 0.0)
    assert e.perf.fitness("small", "write") == pytest.approx(0.97)
