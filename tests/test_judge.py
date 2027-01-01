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


def test_a_client_can_read_its_own_marks_one_by_one():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = make(mark=2)
    e.gate.reserve = 0
    ids = [e.submit(key=k, judge={"sample": 1}, models=["small"], kind=k)[1]["task_id"] for k in ("write", "tag")]
    for _ in range(4):
        e.run(e.cycle())
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    mine = {"X-Intello-Client": e.client["name"]}
    got = c.get("/api/v1/models/judged", headers=mine).json()["marks"]
    assert sorted(m["task_id"] for m in got) == sorted(ids)
    only = c.get("/api/v1/models/judged?kind=tag", headers=mine).json()["marks"]
    assert [(m["task_id"], m["kind"], m["model"], m["mark"], m["flaws"], m["answer_chars"]) for m in only] == [(ids[1], "tag", "small", 0.25, "none", 10)]
    assert c.get("/api/v1/models/judged", headers={"X-Intello-Client": "someone-else"}).json()["marks"] == []


def test_a_marked_answer_can_be_read_for_a_week_even_after_the_ack():
    e = make()
    e.submit(judge={"sample": 1}, models=["small"], kind="write")
    e.run(e.cycle())
    e.run(e.cycle())
    cid = e.client["client_id"]
    m = e.worker.judge.marks(cid)[0]
    e.store.ack(cid, [m["task_id"]])
    assert e.store.get(cid, m["task_id"])["result"] is None
    e.t[0] += 6 * 86400
    e.store.purge()
    assert e.worker.judge.marks(cid)[0]["answer"] == "An answer."
    e.t[0] += 2 * 86400
    e.store.purge()
    left = e.worker.judge.marks(cid)[0]
    assert left["answer"] is None and left["mark"] == 0.75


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


def test_a_model_does_not_mark_itself_at_another_provider():
    e = Env(env=ENV3, reg={**REG3, "models": {"nova@p1": _model("p1", "a1", "large"), "nova@p3": _model("p3", "a3", "large")}})
    e.worker.judge = judge.Judge(e.store, e.perf, rng=lambda: 0.0)
    e.submit(judge={"sample": 1}, models=["nova@p1"])
    e.run(e.cycle())
    assert e.store.list("cl_custodian") == []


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


def test_a_model_with_plenty_of_recent_marks_gets_no_more_for_now():
    """232 of 258 waiting checks were for models with 63 to 265 marks, while a new one had none."""
    e = make()
    fill(e, "small", 60, mark=0.8)
    e.submit(judge={"sample": 0.1}, models=["small"], kind="write")
    e.submit(judge={"sample": 0.1}, models=["small"], kind="other", key="b")        # per kind
    for _ in range(5):
        e.run(e.cycle())
    assert len(e.asked) == 1
    e.t[0] += 4 * 86400                                                 # the marks grow old: the model may have changed
    e.submit(judge={"sample": 0.1}, models=["small"], kind="write", key="c")
    for _ in range(5):
        e.run(e.cycle())
    assert len(e.asked) == 2


def test_marks_that_are_still_waiting_count_too():
    """Seen live: a model with 58 of its 60 marks had 47 more waiting for a free judge."""
    e = make()
    fill(e, "small", 58, mark=0.8)
    for i in range(6):
        e.submit(judge={"sample": 0.1}, models=["small"], kind="write", key=f"w{i}")
    e.submit(judge={"sample": 0.1}, models=["mid"], kind="write", key="m")          # another model has its own count
    for _ in range(12):
        e.run(e.cycle())
    assert e.perf.marks("small", "write", 3) == 60 and e.perf.marks("mid", "write", 3) == 1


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


def test_a_model_with_few_marks_counts_as_average():
    """Seen live: three low marks pulled a model down by 30 %, while the marks of one model scatter by 0.28."""
    e = make()
    fill(e, "small", 20, 0.8)
    fill(e, "mid", 20)
    fill(e, "big", 20)
    for i in range(3):
        e.perf.judge(f"mid{i}", 0.0)
    f = {m: e.perf.fitness(m, "write") for m in ("small", "mid", "big")}
    assert f["mid"] == pytest.approx(f["big"]) and f["mid"] > 0.8


def test_a_handful_of_marks_changes_nothing_yet():
    e = make()
    fill(e, "small", 20)
    fill(e, "mid", 20)
    for i in range(4):
        e.perf.judge(f"small{i}", 0.0)
    assert e.perf.fitness("small", "write") == pytest.approx(0.97)


def test_a_replaced_answer_can_still_be_scored():
    """A client scores a SKIP 0, a second model says SKIP too: the first one was right, but its task is gone."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = make()
    old = e.submit(key="k", models=["small"])[1]["task_id"]
    e.run(e.cycle())
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    send = lambda tid, s, who=e.client["name"]: c.post(f"/api/v1/tasks/{tid}/feedback", json={"score": s}, headers={"X-Intello-Client": who})
    assert send(old, 0).json() == {"runs_updated": 1}
    assert send(old, 1, "someone-else").status_code == 404           # another client's task
    new = e.submit(key="k", models=["small"], replace=True)[1]["task_id"]
    assert new != old and e.store.row(old) is None
    assert send(old, 1.0).json() == {"runs_updated": 1}
    assert e.perf.task_runs(old)[-1]["score"] == 1.0
    assert send("tsk_unknown", 1.0).status_code == 404
