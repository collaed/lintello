"""Canaries: models are checked on idle budget; failing, retired and unproven ones are kept away from clients."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_tasks import Env, T0  # noqa: E402
from test_policies import ENV3, REG3, cand  # noqa: E402
from intello import canary, llmcall, tasks  # noqa: E402

GOOD = '{"count": 42, "colour": "blue"}'


def make(answers, reg=REG3):
    """answers: model -> text or exception; anything else answers correctly."""
    async def caller(c, messages, max_tokens):
        seen.append((c.model.name, messages[-1]["content"]))
        a = answers.get(c.model.name, GOOD)
        if isinstance(a, Exception):
            raise a
        return llmcall.CallResult(a, 60, 12, {})
    seen = []
    e = Env(env=ENV3, reg=reg, caller=caller)
    e.seen, e.answers = seen, answers
    return e


def canaries(e, n=3):
    for _ in range(n):
        e.run(e.worker.run_canary())


def test_every_model_is_checked_once_a_day_with_synthetic_text_and_feeds_the_ledger():
    e = make({})
    e.submit(prompt="SECRET client text", mode="idle")
    canaries(e, 6)
    assert sorted(m for m, _ in e.seen) == ["big", "mid", "small"]            # once each, not six calls
    assert not any("SECRET" in t for _, t in e.seen)
    assert e.perf.by_kind("small")["canary"]["success_rate"] == 1.0
    e.t[0] += 86401
    canaries(e, 1)
    assert len(e.seen) == 4


def test_two_wrong_answers_block_a_model_one_does_not_and_a_pass_restores_it():
    e = make({"small": '{"count": 41, "colour": "blue"}'})
    canaries(e)
    small = cand(e, "small")
    assert e.store.canary.blocked(small) is None                              # one odd answer is not proof
    e.t[0] += canary.RETRY_S + 1
    canaries(e)
    assert e.store.canary.blocked(small) == "canary_failed"
    _, t = e.submit(mode="interactive")
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert {"candidate": "a1/small", "provider": "p1", "reason": "canary_failed"} in x["removed"]
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"                   # the client never meets it
    e.answers.clear()
    e.t[0] += canary.BLOCKED_RETRY_S + 1
    canaries(e)
    assert e.store.canary.blocked(small) is None


def test_a_task_that_names_only_blocked_models_is_told_so():
    e = make({"small": llmcall.classify(404, "model is no longer available", {})})
    canaries(e)
    _, t = e.submit(models=["small"])
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert "a1/small (canary_failed)" in x["summary"]
    v = e.store.validate(e.client, {"kind": "k", "prompt": "x", "models": ["small"]})
    assert "a1/small (canary_failed)" in v["summary"]


def test_a_retired_model_is_blocked_at_once_and_stays_blocked_after_its_hold():
    e = make({"small": llmcall.classify(404, "model is no longer available", {})})
    canaries(e)
    small = cand(e, "small")
    assert e.gate.held_reason(small) == "model_gone" and e.store.canary.blocked(small)
    e.t[0] += 86400 + 60                                                      # hold over, still not trusted
    assert e.gate.held_until(small) is None and e.store.canary.blocked(small)
    again = tasks.TaskStore(e.reg, e.gate, e.store.db_path, lambda: e.t[0], ENV3)
    assert again.canary.blocked(small) == "canary_failed"                     # survives a restart


def test_a_client_task_that_meets_a_retired_model_blocks_it_too():
    e = make({"small": llmcall.classify(404, "model is no longer available", {})})
    _, t = e.submit(mode="interactive")
    e.run(e.cycle())
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "done" and e.store.canary.blocked(cand(e, "small"))


def test_rate_limits_and_bad_keys_say_nothing_about_the_model():
    e = make({"small": llmcall.ProviderError("rate_limit", 429, "slow", retry_after=30),
              "mid": llmcall.ProviderError("auth", 401, "bad key")})
    canaries(e)
    assert e.store.canary.state(cand(e, "small")) is None and e.store.canary.state(cand(e, "mid")) is None
    assert e.gate.held_reason(cand(e, "mid")) == "auth"


def test_a_model_on_probation_is_matched_only_after_its_first_pass():
    reg = copy.deepcopy(REG3)
    reg["models"]["small"]["probation"] = True
    e = make({}, reg)
    small = cand(e, "small")
    _, t = e.submit(mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"
    canaries(e)
    assert e.store.canary.blocked(small) is None


def test_canaries_leave_a_busy_account_alone_and_can_be_switched_off():
    e = make({})
    e.worker.busy = {"a1": 1, "a2": 1, "a3": 1}
    canaries(e)
    assert e.seen == []
    e.worker.busy = {}
    e.store.canary.every_s = 0
    canaries(e)
    assert e.seen == []


def test_release_hold_endpoint():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = make({})
    e.gate.hold(cand(e, "mid"), T0 + 86400, "auth", scope="account")
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    assert c.delete("/api/v1/admin/holds/a2").json()["released"] == 1
    assert e.gate.held_until(cand(e, "mid")) is None
    assert c.delete("/api/v1/admin/holds/nope").status_code == 404


def test_looking_for_a_model_to_check_is_not_done_after_every_pass():
    """121 models were asked after each pass, several times a second: a fifth of the service's only thread, for checks that are hours apart."""
    e, asked = make({}), []
    e.store.canary.due = lambda cands, now: asked.append(now) or []
    for step in (0, 1, 5, 14, 15, 16, 29, 30):
        e.t[0] = T0 + step
        e.run(e.worker._probe_bg())
    assert [t - T0 for t in asked] == [0, 15, 30]
