"""Provider/model/data filters (issue #4), groups + affinity + min_quality (issue #5), system/temperature."""
import asyncio
import contextlib
import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_tasks import BODY, Env, T0  # noqa: E402
from intello import llmcall, tasks  # noqa: E402

LIM = [{"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"}]


def _model(provider, acct, tier):
    return {"provider": provider, "model": provider + "-1", "tier": tier, "accounts": [acct], "context_window": 100000,
            "features": ["text"], "limits": LIM}


REG3 = {
    "defaults": {"idle_pressure_threshold": 0.6, "interactive_reserve": 0.2},
    "providers": {"p1": {"base_url": "http://p1.invalid/v1", "data_policy": {"trains_on_inputs": False}},
                  "p2": {"base_url": "http://p2.invalid/v1", "data_policy": {"trains_on_inputs": "unknown"}},
                  "p3": {"base_url": "http://p3.invalid/v1", "data_policy": {"trains_on_inputs": True}}},
    "accounts": {"a1": {"provider": "p1", "key_env": ["K1"], "limits": []},
                 "a2": {"provider": "p2", "key_env": ["K2"], "limits": []},
                 "a3": {"provider": "p3", "key_env": ["K3"], "limits": []}},
    "models": {"small": _model("p1", "a1", "lite"), "mid": _model("p2", "a2", "medium"),
               "big": _model("p3", "a3", "large")},
}
ENV3 = {"K1": "x", "K2": "x", "K3": "x"}


def env3(**kw):
    return Env(env=ENV3, reg=REG3, **kw)


def cand(e, name):
    return [c for c in e.reg.candidates(ENV3) if c.model.name == name][0]


def err(e, **kw):
    with pytest.raises(tasks.TaskError) as x:
        e.submit(**kw)
    return x.value


# ---- #4 filters ----------------------------------------------------------
def test_provider_allow_list_and_deny_list():
    e = env3()
    _, t = e.submit(providers=["p2"], mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"
    _, t2 = e.submit(exclude_providers=["p1", "p2"], mode="interactive", key="x")
    e.run(e.cycle())
    assert e.store.row(t2["task_id"])["model_used"] == "big"


def test_models_filter_and_unknown_names_are_rejected():
    e = env3()
    _, t = e.submit(models=["big"], mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "big"
    assert err(e, providers=["nope"]).status == 422
    assert err(e, models=["nope"]).status == 422


def test_nothing_left_names_the_filter_that_removed_the_last_candidate():
    e = env3()
    x = err(e, providers=["p1"], min_tier="medium")      # capability alone leaves mid and big; providers removes both
    assert x.status == 422 and x.body["error"]["code"] == "no_capable_model"
    assert x.body["error"]["failed_constraint"] == "providers" and x.body["error"]["reason"] == "provider_not_allowed"
    assert x.body["error"]["closest_model"] in ("mid", "big")
    y = err(e, models=["small"], min_tier="large")
    assert y.body["error"]["failed_constraint"] == "models"
    z = err(e, min_tier="large", data="no_training")      # only big is large, and big trains on inputs
    assert z.body["error"]["failed_constraint"] == "data" and z.body["error"]["reason"] == "data_policy"
    cap = err(e, needs=["vision"])                          # no filter involved: the capability message stays
    assert cap.body["error"]["failed_constraint"] == "needs"


def test_no_training_fails_closed_on_unknown_and_any_admits_it():
    e = env3()
    v = e.store.validate(e.client, {**{"prompt": "p", "input": {"text": "t"}}, "data": "no_training"})
    assert v["capable_models"] == ["small"]
    removed = {r["candidate"]: r["reason"] for r in v["removed_by_filters"]}
    assert removed == {"a2/mid": "data_policy", "a3/big": "data_policy"}
    v2 = e.store.validate(e.client, {"prompt": "p", "input": {"text": "t"}, "data": "any"})
    assert v2["capable_models"] == ["big", "mid", "small"]


def test_client_policy_is_a_default_a_task_can_narrow_but_never_widen():
    e = env3()
    e.store.set_policy(e.client["client_id"], {"providers": ["p1", "p2"], "data": "no_training"})
    client = e.store.ensure_client("tester")
    assert e.store.client_policy(client)["data"] == "no_training"
    # widening attempts: p3 is outside the client's allow-list, and data any cannot lift no_training
    with pytest.raises(tasks.TaskError) as x:
        e.store.submit(client, {"prompt": "p", "providers": ["p3"], "data": "any"})
    assert x.value.body["error"]["failed_constraint"] == "providers"
    st, t = e.store.submit(client, {"prompt": "p", "providers": ["p1", "p3"], "mode": "interactive"})
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "small"      # intersection p1, and p1 is the only no_training
    x2 = None
    with pytest.raises(tasks.TaskError) as x2:
        e.store.submit(client, {"prompt": "p", "providers": ["p2"], "key": "k2"})   # p2 is allowed but unknown
    assert x2.value.body["error"]["failed_constraint"] == "data"


def test_a_second_opinion_leaves_out_the_model_that_gave_the_first():
    """BrainyCat: ask again without a poor score first and without changing the prompt."""
    e = env3()
    _, t = e.submit(mode="interactive", key="q")
    e.run(e.cycle())
    first = e.store.row(t["task_id"])["model_used"]
    status, t2 = e.submit(mode="interactive", key="q/2", exclude_models=[first])
    assert status == 202
    e.run(e.cycle())
    assert e.store.row(t2["task_id"])["model_used"] not in (None, first)
    assert e.store.row(t["task_id"])["model_used"] == first                             # the first answer is still there
    assert err(e, key="z", exclude_models=["nope"]).status == 422
    x = err(e, key="z", exclude_models=["small", "mid", "big"])
    assert x.body["error"]["code"] == "no_capable_model" and x.body["error"]["failed_constraint"] == "models"
    assert "exclude_models" not in json.loads(e.store.row(t["task_id"])["filters"])     # hashes of kept answers stay the same


def test_a_client_lists_who_answered_what_and_its_scores_even_after_ack_and_replace():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = env3()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    h = {"X-Intello-Client": "web"}
    body = {"prompt": "p", "kind": "write", "key": "k1", "mode": "interactive"}
    one = c.post("/api/v1/tasks", json=body, headers=h).json()["task_id"]
    e.run(e.cycle())
    c.post(f"/api/v1/tasks/{one}/feedback", json={"score": 0}, headers=h)
    c.post(f"/api/v1/tasks/{one}/ack", headers=h)
    two = c.post("/api/v1/tasks", json={**body, "replace": True}, headers=h).json()["task_id"]
    e.run(e.cycle())
    c.post("/api/v1/tasks", json={**body, "key": "k2"}, headers={"X-Intello-Client": "other"})
    e.run(e.cycle())
    get = lambda q="": c.get("/api/v1/answers" + q, headers=h).json()
    rows = get()["answers"]
    assert [(r["task_id"], r["key"], r["score"]) for r in rows] == [(two, "k1", None), (one, "k1", 0.0)]     # newest first, only its own
    assert set(rows[0]) == {"task_id", "kind", "key", "model", "score", "at"} and rows[0]["model"] != rows[1]["model"]
    assert [r["task_id"] for r in get("?below=0.5")["answers"]] == [one]
    assert get("?kind=other")["answers"] == [] and get("?key=k2")["answers"] == []
    page = get("?limit=1")
    assert [r["task_id"] for r in page["answers"]] == [two]
    assert [r["task_id"] for r in get(f"?limit=1&before={page['next']}")["answers"]] == [one]
    assert get("?limit=2")["next"] is None                                  # nothing older
    e.t[0] += 90000
    assert get()["answers"] == [] and len(get("?since=2020-01-01T00:00:00Z")["answers"]) == 2     # the last 24 hours unless asked
    assert c.get("/api/v1/answers?since=yesterday", headers=h).status_code == 422


def test_policy_is_visible_over_http_and_validated():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = env3()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    h = {"X-Intello-Client": "web"}
    cid = c.get("/api/v1/me", headers=h).json()["client_id"]
    assert c.put(f"/api/v1/admin/clients/{cid}/policy", json={"data": "no_training", "exclude_providers": ["p3"]}).status_code == 200
    me = c.get("/api/v1/me", headers=h).json()
    assert me["policy"]["data"] == "no_training" and me["policy"]["exclude_providers"] == ["p3"]
    assert c.put(f"/api/v1/admin/clients/{cid}/policy", json={"providers": ["zzz"]}).status_code == 422
    r = c.post("/api/v1/tasks", json={"prompt": "p", "min_tier": "large"}, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_capable_model"
    s = c.get("/api/v1/tasks/stats", headers=h).json()
    assert sum(sum(v.values()) for v in s["rejected_submits_by_day"].values()) >= 1


def test_retry_after_a_failure_never_strands_a_filtered_task():
    async def caller(cand, messages, max_tokens):
        raise llmcall.ProviderError("server", 503, "down")
    e = env3(caller=caller)
    _, t = e.submit(providers=["p1"], max_attempts=3, mode="interactive")
    for _ in range(4):
        e.run(e.cycle())
        e.t[0] += 4000
    row = e.store.row(t["task_id"])
    assert row["attempts"] == 3 and json.loads(row["excluded_models"]) == []     # the only allowed model is never excluded


def test_explain_lists_removed_candidates_and_shows_candidates_while_backing_off():
    e = env3()
    _, t = e.submit(providers=["p1", "p2"], mode="idle")
    e.store.retry_later(t["task_id"], 600, count_attempt=False)
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert {r["candidate"] for r in x["removed"]} == {"a3/big"} and "backing off" in x["summary"]
    assert {r["candidate"] for r in x["candidates"]} == {"a1/small", "a2/mid"}


def test_stats_count_candidates_removed_by_policy():
    e = env3()
    e.submit(providers=["p1"], mode="idle")
    s = e.store.stats(e.client["client_id"])
    assert s["candidates_removed_for_queued_tasks"] == {"provider_not_allowed": 2}


# ---- #5 groups, affinity, min_quality -----------------------------------------
def test_group_pins_to_the_first_model_and_later_tasks_follow_it():
    e = env3()
    _, a = e.submit(group="doc1", affinity="prefer", needs=["text"], mode="interactive", key="a")
    e.run(e.cycle())
    first = e.store.row(a["task_id"])["model_used"]
    assert first == "small" and e.store.group_info(e.client["client_id"], "doc1")["pinned_model"] == "small"
    _, b = e.submit(group="doc1", affinity="prefer", mode="interactive", key="b", min_tier="medium")
    e.t[0] += 1
    e.run(e.cycle())                                             # small is below medium, so b waits for... nothing else
    row = e.store.row(b["task_id"])
    assert row["status"] == "done" and row["model_used"] != "small"
    v = e.store.get(e.client["client_id"], b["task_id"])
    assert v["group"] == "doc1" and v["pinned_model"] == "small" and v["affinity_met"] is False


def test_prefer_waits_for_the_pinned_model_then_falls_back_and_reports_it():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    e.gate.hold(cand(e, "small"), T0 + 500, "429")               # busy, expected back within the wait
    _, t = e.submit(group="g", affinity="prefer", affinity_wait_s=600, mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "queued"        # waits
    e.t[0] += 490
    e.gate.hold(cand(e, "small"), T0 + 900, "429")               # busy again: the wait runs out
    e.t[0] += 111
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["model_used"] != "small" and v["affinity_met"] is False


def test_prefer_does_not_wait_when_the_pin_has_no_slot_before_the_wait_ends():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    e.gate.hold(cand(e, "small"), T0 + 7200, "429")               # free again in 2 h, but the wait is only 10 min
    _, t = e.submit(group="g", affinity="prefer", affinity_wait_s=600, mode="interactive")
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["affinity_met"] is False


def test_explain_says_when_a_task_is_waiting_for_its_pinned_model():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    e.gate.hold(cand(e, "small"), T0 + 300, "429")
    _, t = e.submit(group="g", affinity="prefer", affinity_wait_s=600, mode="interactive")
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert not any(c["can_run_now"] for c in x["candidates"]) and "no eligible model" in x["summary"]
    assert any("pinned model" in r for c in x["candidates"] for r in c["reasons"])


def test_prefer_does_not_wait_for_a_model_that_is_gone():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    e.gate.hold(cand(e, "small"), T0 + 86400, "model_gone")
    _, t = e.submit(group="g", affinity="prefer", affinity_wait_s=3600, mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "done"


def test_require_waits_then_fails_with_a_distinct_code_when_the_pin_is_gone():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    e.gate.hold(cand(e, "small"), T0 + 7200, "429")
    _, t = e.submit(group="g", affinity="require", mode="interactive")
    e.t[0] += 3000
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "queued"        # a busy pin is waited for, however long
    e.gate.hold(cand(e, "small"), e.t[0] + 86400, "model_gone")
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "failed" and v["error"]["code"] == "pinned_model_unavailable"
    e.store.pin_group(e.client["client_id"], "g", "mid")           # restart the group deliberately
    _, t2 = e.submit(group="g", affinity="require", mode="interactive", key="again")
    e.run(e.cycle())
    assert e.store.row(t2["task_id"])["model_used"] == "mid"


def test_a_group_can_start_on_a_chosen_model_without_a_first_task():
    e = env3()
    _, t = e.submit(group="g", affinity="require", models=["big", "mid"], mode="interactive")
    assert e.store.group_info(e.client["client_id"], "g")["pinned_model"] == "big"
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "big"


def test_require_422_when_the_pinned_model_cannot_serve_the_task():
    e = env3()
    e.store.pin_group(e.client["client_id"], "g", "small")
    x = err(e, group="g", affinity="require", min_tier="large")
    assert x.body["error"]["failed_constraint"] == "affinity"


def test_affinity_needs_a_group_and_group_filter_lists_tasks():
    e = env3()
    assert err(e, affinity="prefer").status == 422
    e.submit(group="one", key="1")
    e.submit(group="two", key="2")
    assert [t["group"] for t in e.store.list(e.client["client_id"], group="one")] == ["one"]


def test_min_quality_uses_the_ledger_but_admits_models_without_evidence():
    e = env3()
    for i in range(6):                                            # 'small' scores poorly for kind 'structure'
        e.perf.record("small", 100, "ok", 1.0, 10, task_id=f"x{i}", kind="structure")
        e.perf.feedback(f"x{i}", 0.2)
    assert e.perf.quality("small", "structure") == {"score": 0.2, "samples": 6, "margin": 0.0}
    assert e.perf.quality("mid", "structure") is None
    _, t = e.submit(kind="structure", min_quality=0.5, mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"       # small excluded; mid has no data, so it is admitted
    _, u = e.submit(kind="other", min_quality=0.5, mode="interactive", key="o")
    e.run(e.cycle())
    assert e.store.row(u["task_id"])["model_used"] == "small"     # the poor score is for another kind
    assert err(e, min_quality=2).status == 422


# ---- system and temperature ---------------------------------------------------
def test_system_and_temperature_reach_the_provider_call():
    seen = {}

    async def caller(cand, messages, max_tokens, temperature=None):
        seen.update(messages=messages, temperature=temperature)
        return llmcall.CallResult("ok", 5, 5, {})
    e = env3(caller=caller)
    e.submit(system="Answer like a pirate.", temperature=0.2, mode="interactive")
    e.run(e.cycle())
    assert seen["temperature"] == 0.2 and "Answer like a pirate." in seen["messages"][0]["content"]
    assert err(e, temperature=3).status == 422


def test_new_fields_change_the_idempotency_hash_only_when_used():
    e = env3()
    st, a = e.submit(key="k")
    st2, _ = e.submit(key="k")
    assert (st, st2) == (202, 200)                                 # same payload, same task
    with pytest.raises(tasks.TaskError) as x:
        e.submit(key="k", temperature=0.5)
    assert x.value.status == 409


def test_holds_report_their_reason():
    e = env3()
    e.gate.hold(cand(e, "mid"), T0 + 600, "model_gone")
    snap = {s["candidate"]: s for s in e.gate.snapshot()}
    assert snap["a2/mid"]["held_reason"] == "model_gone" and snap["a1/small"]["held_reason"] is None


# ---- capacity forecast -----------------------------------------------------------
def test_capacity_counts_rolling_fixed_and_interval_rules_and_splits_committed_from_free():
    from intello import capacity
    reg = copy.deepcopy(REG3)
    reg["models"]["small"]["limits"] = [{"unit": "requests", "amount": 10, "per": "day", "mode": "rolling"}]
    reg["models"]["mid"]["limits"] = [{"unit": "requests", "amount": 50, "per": "day", "mode": "fixed",
                                       "reset": {"at": "00:00", "tz": "UTC"}}]
    reg["models"]["big"]["limits"] = [{"unit": "requests", "mode": "interval", "every_s": 1000}]
    e = Env(env=ENV3, reg=reg)
    f = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f["by_model"]["small"]["calls"] == 10                       # 10 left, a 1 h horizon frees nothing more
    assert f["by_model"]["big"]["calls"] == 4                          # ready now, then every 1000 s: 1 + 3
    mid = f["by_model"]["mid"]["calls"]
    assert 0 <= mid <= 50                                              # fixed: what is left, plus the refill if in range
    f2 = capacity.forecast(e.store, e.gate, e.perf, 3 * 86400, 1500, T0)   # three days: windows recycle
    assert f2["by_model"]["small"]["calls"] == 30 and f2["by_model"]["mid"]["calls"] >= 150
    for i in range(4):
        e.submit(key=f"c{i}", providers=["p1"], mode="idle")          # small is the only model these may use
    f3 = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f3["by_model"]["small"]["committed"] == 4 and f3["by_model"]["small"]["free"] == 6
    assert f3["totals"]["free"] == f3["totals"]["calls"] - f3["totals"]["committed"]


def test_capacity_queue_beyond_the_budget_is_reported_as_not_covered():
    from intello import capacity
    reg = copy.deepcopy(REG3)
    for m in reg["models"].values():
        m["limits"] = [{"unit": "requests", "amount": 2, "per": "day", "mode": "rolling"}]
    e = Env(env=ENV3, reg=reg)
    for i in range(10):
        e.submit(key=f"q{i}", mode="idle")
    f = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f["totals"]["committed"] == 6 and f["totals"]["queued_not_covered"] == 4 and f["totals"]["free"] == 0
    assert f["by_tier"]["lite"]["committed"] == 2                      # cheapest sufficient model first


def test_capacity_shared_account_limit_caps_the_sum_and_holds_remove_capacity():
    from intello import capacity
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"]["limits"] = [{"unit": "requests", "amount": 5, "per": "day", "mode": "rolling"}]
    reg["models"]["mid"]["accounts"] = ["a1"]                          # small and mid share account a1
    e = Env(env=ENV3, reg=reg)
    f = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f["by_model"]["small"]["calls"] == 5 and f["by_model"]["mid"]["calls"] == 5     # each could use all of it
    assert f["totals"]["calls"] == 5 + f["by_model"]["big"]["calls"]                          # but it exists only once
    e.submit(key="s", providers=["p1"], mode="idle")
    g = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert g["by_model"]["mid"]["free"] == 4 and g["totals"]["free"] == f["totals"]["free"] - 1
    e.gate.hold(cand(e, "big"), T0 + 86400, "model_gone")
    f2 = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f2["by_model"]["big"]["calls"] == 0 and "held (model_gone)" in f2["by_model"]["big"]["limited_by"]


def test_capacity_token_limits_turn_into_calls_and_http_route_is_cached():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    reg = copy.deepcopy(REG3)
    reg["models"]["small"]["limits"] = [{"unit": "tokens", "amount": 8000, "per": "minute", "mode": "rolling"}]
    e = Env(env=ENV3, reg=reg)
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    a = c.get("/api/v1/capacity?within=3600&tokens_per_call=2000").json()
    assert a["mode"] == "idle" and a["by_model"]["small"]["calls"] == 172              # the default is what an idle task may use
    a = c.get("/api/v1/capacity?within=3600&tokens_per_call=2000&mode=interactive").json()
    assert a["by_model"]["small"]["calls"] == 240 and a["totals"]["calls"] < 1000   # 8000 tokens a minute, 2000 per call, 60 minutes
    assert a["cache_ttl_s"] == 45 and a["age_s"] == 0
    e.t[0] += 10
    b = c.get("/api/v1/capacity?within=3600&tokens_per_call=2000&mode=interactive").json()
    assert b["computed_at"] == a["computed_at"] and b["age_s"] == 10     # served from the cache
    assert c.get("/api/v1/capacity?within=5").status_code == 422


def test_capacity_does_not_count_an_account_parked_for_auth_even_if_the_hold_lapses_in_the_horizon():
    from intello import capacity
    e = env3()
    e.gate.hold(cand(e, "mid"), T0 + 600, "auth", scope="account")
    f = capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)
    assert f["by_model"]["mid"]["calls"] == 0
    e.gate.hold(cand(e, "small"), T0 + 600, "429")                   # a short 429 hold does lapse inside the horizon
    assert capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)["by_model"]["small"]["calls"] > 0


# ---- quality in the choice of model ----------------------------------------
def seed(e, model, kind="write", ok=6, bad=0, score=None):
    for i in range(ok + bad):
        tid = f"{model}-{kind}-{i}-{score}"
        e.perf.record(model, 100, "ok" if i < ok else "invalid_output", 1.0, 5, tid, kind)
        if score is not None:
            e.perf.feedback(tid, score)


def used(e, **kw):
    _, t = e.submit(**{"kind": "write", "mode": "interactive", "key": None, **kw})
    e.run(e.cycle())
    return e.store.row(t["task_id"])["model_used"]


def test_a_clearly_better_free_model_goes_first():
    e = env3()
    assert used(e) == "small"                                    # no evidence: the smallest model, as before
    seed(e, "small", score=0.5)
    seed(e, "mid", score=0.95)
    assert used(e) == "mid"


def test_quality_is_blended_with_cost_and_never_blocks():
    e = env3()
    seed(e, "small", score=0.8)
    seed(e, "mid", score=0.95)                                   # +0.15 does not pay for one tier up (needs 0.2)
    assert used(e) == "small"
    e = env3()
    seed(e, "small", score=0.2)
    seed(e, "mid", score=0.95)
    e.gate.hold(cand(e, "mid"), e.t[0] + 3600, "429")
    assert used(e) == "small"                                    # the better one has no slot: this one runs


def test_unscored_models_keep_their_chance_and_do_not_displace_scored_ones(monkeypatch):
    for exploring, model in ((True, "small"), (False, "mid")):   # small has no runs at all
        monkeypatch.setattr(tasks, "explores", lambda _: exploring)
        e = env3()
        seed(e, "mid", score=0.95)
        assert used(e) == model
    e = env3()
    seed(e, "small", score=0.7)
    seed(e, "mid")                                               # runs, but no scores: counted at the kind's average
    assert used(e) == "small"


def test_a_model_whose_answers_are_unusable_steps_aside_without_any_client_score():
    e = env3()
    seed(e, "small", ok=0, bad=6)
    seed(e, "mid")
    assert used(e) == "mid"
    assert used(e, key="other", prompt="p2", models=["small"]) == "small"   # an explicit choice is respected


def test_quality_and_speed_never_make_two_models_wait_for_each_other():
    e = env3()
    for i in range(6):
        e.perf.record("small", 100, "ok", 0.5, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 30.0, 5, f"m{i}", "write")
        e.perf.feedback(f"s{i}", 0.3)
        e.perf.feedback(f"m{i}", 1.0)
    assert used(e) == "small"                                    # interactive: the slow model yields, the fast one runs


# ---- empty answers -----------------------------------------------------------
def test_an_empty_answer_moves_to_another_model_without_using_an_attempt():
    async def reply(c, messages, max_tokens):
        return llmcall.CallResult("<thought>* Topic: rain, cut off" if c.model.name == "small" else "fine", 10, 0, {})
    e = env3(caller=reply)
    _, t = e.submit(mode="interactive", max_attempts=1)
    e.run(e.cycle())
    e.run(e.cycle())
    r = e.store.get(e.client["client_id"], t["task_id"])
    assert (r["status"], r["model_used"], r["attempts"]) == ("done", "mid", 1)


# ---- result cache for model tasks ------------------------------------------
def cenv():
    e = env3()

    async def reply(c, messages, max_tokens, temperature=None):
        e.calls.append(c.model.name)
        return llmcall.CallResult("An answer.", 50, 10, {})
    e.worker.caller = reply
    return e


def view(e, t, client=None):
    return e.store.get((client or e.client)["client_id"], t["task_id"])


def test_model_cache_is_opt_in_per_client_and_keyed_on_the_whole_request():
    e = cenv()
    kw = dict(mode="interactive", system="s", temperature=0.2)
    _, a = e.submit(key=None, cache=True, **kw)
    e.run(e.cycle())
    calls = len(e.calls)
    _, b = e.submit(key=None, cache=True, **kw)
    assert b["status"] == "done" and b["usage"]["cached"] and b["result"] == view(e, a)["result"]
    assert b["model_used"] == view(e, a)["model_used"]
    for other in ({"temperature": 0.3}, {"system": "z"}, {"cache": False}, {"providers": ["p1"]},
                  {"output": {"format": "text", "max_tokens": 99}}, {"prompt": "another"}):
        assert e.submit(**{**kw, "key": None, "cache": True, **other})[1]["status"] == "queued", other
    assert e.store.submit(e.store.ensure_client("someone-else"), {**BODY, "key": None, "cache": True, **kw})[1]["status"] == "queued"
    assert len(e.calls) == calls
    e.t[0] += tasks.RESULT_CACHE_S + 1
    assert e.submit(key=None, cache=True, **kw)[1]["status"] == "queued"


def test_ack_drops_the_cached_copy_unless_kept_and_a_bad_score_always_does():
    for mode, after_ack in ((True, "queued"), ("keep", "done")):
        e = cenv()
        _, a = e.submit(key=None, cache=mode, mode="interactive")
        e.run(e.cycle())
        e.store.ack(e.client["client_id"], [a["task_id"]])
        assert e.submit(key=None, cache=mode, mode="interactive")[1]["status"] == after_ack
    e.store.drop_cached(e.client["client_id"], [a["task_id"]])          # what feedback below 0.5 does
    assert e.submit(key=None, cache="keep", mode="interactive")[1]["status"] == "queued"


def test_a_cached_answer_does_not_break_a_group_that_requires_one_model():
    e = cenv()
    kw = dict(mode="interactive", cache="keep", affinity="require")
    e.submit(key=None, group="g1", **kw)
    e.run(e.cycle())                                                    # small answers
    assert e.submit(key=None, group="g2", **kw)[1]["pinned_model"] == "small"     # the hit pins the new group
    e.store.pin_group(e.client["client_id"], "g3", "big")
    assert e.submit(key=None, group="g3", **kw)[1]["status"] == "queued"


def test_cache_values_are_validated():
    e = env3()
    assert err(e, cache="yes").status == 422
    assert err(e, cache=True, input={"ref": "http://192.168.3.5/x"}).status == 422


# ---- capacity per data policy ----------------------------------------------
def test_capacity_for_one_data_policy_is_a_subset_and_by_provider_adds_up():
    e = env3()
    from intello import capacity
    full = capacity.forecast(e.store, e.gate, e.perf, 86400)
    safe = capacity.forecast(e.store, e.gate, e.perf, 86400, data="no_training")
    assert full["totals"]["calls"] == 300 and safe["totals"]["calls"] == 100
    assert set(safe["by_model"]) == {"small"} and set(safe["by_provider"]) == {"p1"}
    assert sum(p["calls"] for p in full["by_provider"].values()) == 300


def test_keep_on_a_hit_keeps_an_answer_that_was_stored_until_ack():
    e = cenv()
    e.submit(key=None, cache=True, mode="interactive")
    e.run(e.cycle())
    _, b = e.submit(key=None, cache="keep", mode="interactive")
    e.store.ack(e.client["client_id"], [b["task_id"]])
    assert e.submit(key=None, cache="keep", mode="interactive")[1]["status"] == "done"


def reasoner(needs, seen):
    """A model that thinks inside max_tokens: nothing comes out below `needs` tokens."""
    async def reply(c, messages, max_tokens):
        seen.append((c.model.name, max_tokens))
        return llmcall.CallResult('{"a": 1}' if max_tokens >= needs else "", 10, min(needs, max_tokens), {})
    return reply


def test_a_model_that_reasons_inside_max_tokens_gets_headroom_and_keeps_it():
    seen = []
    e = env3(caller=reasoner(1000, seen))
    for _ in range(2):
        _, t = e.submit(key=None, mode="interactive", models=["small"], max_attempts=1, output={"format": "text", "max_tokens": 200})
        e.run(e.cycle())
        assert view(e, t)["status"] == "done"
    assert [m for _, m in seen] == [200, 2200, 2200]            # learned once, then used from the first call


def test_a_json_task_with_only_empty_answers_moves_to_another_model():
    seen = []
    e = env3(caller=reasoner(10 ** 6, seen))
    _, t = e.submit(mode="interactive", max_attempts=1, output={"format": "json", "max_tokens": 200})
    for _ in range(4):
        e.run(e.cycle())
    assert view(e, t)["status"] == "failed" and {n for n, _ in seen} == {"small", "mid", "big"}


def test_a_score_belongs_to_the_run_that_gave_the_answer():
    e = env3()
    e.perf.record("small", 100, "empty", 1.0, 0, "t1", "write")
    e.perf.record("mid", 100, "ok", 1.0, 5, "t1", "write")
    assert e.perf.feedback("t1", 1.0) == 1
    assert e.perf.by_kind("small")["write"]["scored_runs"] == 0 and e.perf.by_kind("mid")["write"]["scored_runs"] == 1


# ---- Groq-style limits: a leaky bucket, and one call over the per-minute token limit ----------------
def rpd(remaining, reset):
    return {"x-ratelimit-remaining-requests": str(remaining), "x-ratelimit-reset-requests": reset}


def test_a_daily_limit_that_refills_evenly_gives_calls_back_before_its_reset_time():
    from intello import capacity
    e = env3()                                                  # small: 100 requests a day
    c = cand(e, "small")
    e.gate.observe(c, rpd(6, "22h33m36s"))                      # 94 used x 864 s: "reset" is when it is full again
    assert not e.gate.check(c, 1, "normal").allowed             # below the 20 % reserve
    d = e.gate.check(c, 1, "normal")
    assert abs(d.wait_until - (T0 + 15 * 864)) < 1              # 21 are needed: 15 more, one per 864 s
    left = capacity.candidate_calls(e.gate, None, c, 86400, 1000, T0)[0]
    assert abs(left - 106) < 1
    e.t[0] += 15 * 864 + 1
    assert e.gate.check(c, 1, "normal").allowed
    e.gate.record(c, 10, "normal")
    assert not e.gate.check(c, 1, "normal").allowed             # our own use is still subtracted


def test_other_reset_headers_keep_their_meaning():
    e = env3()
    c = cand(e, "small")
    e.gate.observe(c, rpd(0, "10m"))                            # not an evenly refilling bucket
    assert abs(e.gate.check(c, 1, "interactive").wait_until - (T0 + 600)) < 1


def test_a_429_waits_for_the_limit_that_was_hit_not_for_the_day_to_refill():
    def ra(**h):
        return llmcall.classify(429, "slow down", {k.replace("_", "-"): v for k, v in h.items()}).retry_after
    day = dict(x_ratelimit_remaining_requests="73", x_ratelimit_reset_requests="6h28m48s")
    assert ra(**day) is None and ra(retry_after="0", **day) == 1 and ra(retry_after="24", **day) == 24
    assert ra(x_ratelimit_remaining_tokens="0", x_ratelimit_reset_tokens="38s", **day) == 38
    assert ra(x_ratelimit_remaining_requests="0", x_ratelimit_reset_requests="10m") == 600


TOO_LARGE = ('{"error":{"message":"Request too large for model `m` on input tokens per minute (ITPM): Limit 7000, '
             'Requested 7015, please reduce your message size and try again."}}')


def test_a_request_over_the_rate_limit_moves_on_at_once_and_fails_clearly_when_nothing_fits():
    async def reply(c, messages, max_tokens):
        if c.model.name != "big":
            raise llmcall.classify(413, TOO_LARGE, {"retry-after": "1"})
        return llmcall.CallResult("ok", 5, 5, {})
    e = env3(caller=reply)
    _, t = e.submit(mode="interactive", max_attempts=1)
    for _ in range(3):
        e.run(e.cycle())
    assert (view(e, t)["status"], view(e, t)["model_used"]) == ("done", "big")
    _, t = e.submit(key=None, mode="interactive", models=["small"])
    e.run(e.cycle())
    assert view(e, t)["error"]["code"] == "request_too_large" and view(e, t)["attempts"] == 1


def test_a_task_no_model_can_take_in_one_minute_is_refused_at_submit_but_a_close_call_is_tried():
    r = copy.deepcopy(REG3)
    for m in r["models"].values():
        m["limits"] = [{"unit": "tokens", "amount": 8000, "per": "minute", "mode": "rolling"}]
    e = Env(env=ENV3, reg=r)
    x = err(e, context_tokens=12000)
    assert x.status == 422 and x.body["error"]["failed_constraint"] == "tokens_per_minute"
    _, t = e.submit(context_tokens=8520, mode="idle")
    e.run(e.cycle())
    assert view(e, t)["status"] == "done"


def test_reasons_say_what_is_left_and_which_limit_blocks():
    e = env3()
    c = cand(e, "small")
    e.gate.observe(c, rpd(8, "22h4m48s"))
    d = e.gate.check(c, 100, "normal")
    assert d.reasons == ["8 of 100 requests per day left, the last 20 are reserved for interactive tasks"]
    assert d.blocking == [{"unit": "requests", "per": "day", "limit": 100.0, "left": 8.0, "needed": 1.0, "kept_free": 20.0,
                           "refills": "evenly", "source": "header"}]
    e.t[0] += 19 * 864
    assert "idle tasks wait until 28 are free" in e.gate.check(c, 100, "idle").reasons[0]


CLOSED = ['{"errors":[{"message":"AiError: Model Agreement: Prior to using this model, you must submit the prompt \'agree\'."}]}',
          '{"errors":[{"message":"AiError: Ai: This account is not allowed to access @cf/x/y-8b."}]}']


@pytest.mark.parametrize("body", CLOSED)
def test_a_403_for_one_model_does_not_park_the_account(body):
    r = copy.deepcopy(REG3)
    r["models"]["small2"] = {**r["models"]["small"], "model": "p1-2"}
    seen = []

    async def reply(c, messages, max_tokens):
        seen.append(c.model.name)
        if c.model.name == "small":
            raise llmcall.classify(403, body, {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(env=ENV3, reg=r, caller=reply)
    _, t = e.submit(mode="interactive", max_attempts=1, providers=["p1"])
    for _ in range(3):
        e.run(e.cycle())
    assert view(e, t)["model_used"] == "small2" and view(e, t)["status"] == "done"
    assert e.gate.held_reason(cand(e, "small")) == "no_access"


def test_a_403_for_the_key_still_parks_the_account():
    assert llmcall.classify(403, '{"error":"Invalid API key"}', {}).kind == "auth"
    assert llmcall.classify(403, "Forbidden", {}).kind == "auth"


def test_a_free_model_that_asks_for_a_sign_in_for_a_moment_does_not_park_the_account():
    """Kilo, 2026-12-27 17:00:18: beam-contributor answered 401, and answered normally again minutes later."""
    body = '{"error":{"code":"PAID_MODEL_AUTH_REQUIRED","message":"You need to sign in to use this model."},"error_type":"paid_model_auth_required"}'
    assert llmcall.classify(401, body, {}).kind == "server"
    assert llmcall.classify(401, '{"error":"You need to sign in"}', {}).kind == "auth"


def test_a_long_queued_task_says_in_one_line_what_it_waits_for():
    e = env3()
    e.gate.observe(cand(e, "small"), rpd(8, "22h4m48s"))
    _, t = e.submit(mode="normal", models=["small"])
    cid = e.client["client_id"]
    line = lambda: e.store.waiting(cid, view(e, t))
    assert line() is None
    e.t[0] += tasks.WAITING_AFTER_S
    assert line().startswith("no eligible model has a free slot until ")
    assert "first in line a1/small: 8 of 100 requests per day left, the last 20 are reserved" in line()
    e.gate.hold(cand(e, "small"), e.t[0] + 600, "429")
    e.t[0] += tasks.SAME_FACTS_S
    assert "on hold after 429 until 20" in line()
    e.store.cancel(cid, t["task_id"])
    assert line() is None


def test_many_waiting_tasks_read_one_after_the_other_share_what_was_read_about_the_models():
    e = env3()
    e.gate.observe(cand(e, "small"), rpd(8, "22h4m48s"))
    ts = [e.submit(mode="normal", models=["small"], prompt="word " * (i + 1))[1] for i in range(5)]
    e.t[0] += tasks.WAITING_AFTER_S
    reads, rows = [], e.gate._rows
    e.gate._rows = lambda *a: reads.append(a) or rows(*a)
    line = lambda t: e.store.waiting(e.client["client_id"], view(e, t))
    first, once = line(ts[0]), len(reads)
    assert once and all(line(t) == first for t in ts[1:]) and len(reads) == once
    e.t[0] += tasks.SAME_FACTS_S
    assert line(ts[0]) and len(reads) == 2 * once                    # then they are read afresh


@pytest.mark.parametrize("mode,calls_back", [("interactive", 0), ("normal", 11), ("idle", 18)])
def test_the_promised_time_is_when_the_call_really_passes(mode, calls_back):
    e = env3()
    c = cand(e, "small")
    e.gate.observe(c, rpd(10, "21h36m"))
    d = e.gate.check(c, 1, mode)
    if calls_back == 0:
        assert d.allowed
        return
    assert abs(d.wait_until - (T0 + calls_back * 864)) < 1
    e.t[0] = d.wait_until + 1
    assert e.gate.check(c, 1, mode).allowed


def test_a_waiting_idle_task_can_be_moved_to_normal():
    e = env3()
    _, t = e.submit(mode="idle")
    cid = e.client["client_id"]
    assert e.store.patch(cid, t["task_id"], {"mode": "normal"})["mode"] == "normal"
    with pytest.raises(tasks.TaskError):
        e.store.patch(cid, t["task_id"], {"mode": "fast"})


def test_unknown_fields_are_reported_instead_of_dropped_silently():
    e = env3()
    _, t = e.submit(min_teir="large", key="k")
    assert t["ignored_fields"] == ["min_teir"]
    assert "ignored_fields" not in e.submit(key="k2")[1]
    assert e.store.validate(e.client, {**BODY, "colour": 1})["ignored_fields"] == ["colour"]
    with pytest.raises(tasks.TaskError) as x:
        e.store.patch(e.client["client_id"], t["task_id"], {"priority": 5, "min_tier": "large"})
    assert "min_tier" in x.value.body["error"]["message"]


# ---- answers cut off at max_tokens -----------------------------------------
def talker(length, seen):
    """Needs `length[model]` tokens for a complete text."""
    async def reply(c, messages, max_tokens):
        seen.append((c.model.name, max_tokens))
        cut = max_tokens < length.get(c.model.name, 0)
        return llmcall.CallResult("A text that stops in the mid" if cut else "A complete text.", 10, max_tokens, {}, cut)
    return reply


def test_a_cut_off_text_is_delivered_but_marked_and_never_cached():
    seen = []
    e = env3(caller=talker({"small": 9000}, seen))
    out = {"format": "text", "max_tokens": 500}
    _, t = e.submit(key=None, mode="interactive", cache="keep", output=out)
    e.run(e.cycle())
    assert view(e, t)["status"] == "done" and view(e, t)["usage"]["truncated"] is True and len(seen) == 1
    assert e.submit(key=None, mode="interactive", cache="keep", output=out)[1]["status"] == "queued"


def test_complete_true_gives_the_room_at_once_then_names_the_length_then_tries_another_model():
    seen = []
    e = env3(caller=talker({"small": 9000, "mid": 2000}, seen))
    _, t = e.submit(mode="interactive", output={"format": "text", "max_tokens": 500, "complete": True})
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 60
    assert seen == [("small", 2500), ("small", 4096), ("mid", 2500)]      # 4096: the most the model can write
    assert view(e, t)["result"]["text"] == "A complete text." and "truncated" not in view(e, t)["usage"]


def test_a_text_cut_off_with_room_to_spare_is_asked_again_with_its_length():
    asked = []

    async def reply(c, messages, max_tokens):
        asked.append((c.model.name, max_tokens, "at most 350 words" in messages[-1]["content"]
                      and "Keep to the language" in messages[-1]["content"]))
        told = asked[-1][2]
        return llmcall.CallResult("A complete text." if told else "Everything again, and", 10, 300 if told else max_tokens, {}, not told)
    e = env3(caller=reply)
    _, t = e.submit(mode="interactive", output={"format": "text", "max_tokens": 500, "complete": True})
    e.run(e.cycle())
    v = view(e, t)
    assert asked == [("small", 2500, False), ("small", 4096, True)]
    assert v["status"] == "done" and v["attempts"] == 1 and v["result"]["text"] == "A complete text."


def test_complete_true_starts_small_where_a_token_limit_leaves_no_room():
    seen = []
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "tokens", "amount": 2000, "per": "minute", "mode": "rolling"}]
    e = Env(env=ENV3, reg=r, caller=talker({}, seen))
    _, t = e.submit(mode="interactive", models=["small"], output={"format": "text", "max_tokens": 500, "complete": True})
    e.run(e.cycle())
    assert seen == [("small", 500)] and view(e, t)["status"] == "done"


def test_models_that_finish_their_texts_go_first():
    e = env3()
    for i in range(6):
        e.perf.record("small", 100, "truncated", 1.0, 500, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 1.0, 300, f"m{i}", "write")
    assert used(e) == "mid"
    for i in range(6):
        e.perf.feedback(f"s{i}", 1.0)               # the client is happy with them: its word counts
        e.perf.feedback(f"m{i}", 1.0)
    assert used(e, prompt="again") == "small"


def test_complete_changes_the_idempotency_hash_only_when_used():
    e = env3()
    _, a = e.submit(key="h", output={"format": "text", "max_tokens": 5})
    assert e.submit(key="h", output={"format": "text", "max_tokens": 5, "complete": False})[1]["task_id"] == a["task_id"]
    assert err(e, key="h", output={"format": "text", "max_tokens": 5, "complete": True}).status == 409


def test_the_provider_finish_reason_is_read():
    import httpx

    def h(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "length"}], "usage": {}})
    assert asyncio.run(llmcall.chat("http://p.invalid", "k", "m", [], 5, transport=httpx.MockTransport(h))).cut


def test_an_account_without_a_key_is_usable_and_sends_no_authorization():
    reg = json.loads(json.dumps(REG3))
    reg["accounts"]["a2"] = {"provider": "p2", "key_env": [], "key_optional": True, "limits": []}
    e = Env(env={"K1": "x", "K3": "x"}, reg=reg)
    e.submit(models=["mid"], mode="interactive")
    e.run(e.cycle())
    assert e.calls == ["mid"]
    import httpx
    seen = []

    def h(r):
        seen.append(r)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})
    asyncio.run(llmcall.chat("http://p.invalid", "", "m", [], 5, transport=httpx.MockTransport(h)))
    assert "authorization" not in seen[0].headers


def test_truncated_is_in_the_event_feed_too():
    e = env3(caller=talker({"small": 9000}, []))
    e.submit(mode="interactive", output={"format": "text", "max_tokens": 500})
    e.run(e.cycle())
    done = [x for x in e.store.events_since(e.client["client_id"])["events"] if x["event"] == "task.done"]
    assert done[0]["usage"]["truncated"] is True


# ---- accounts billed in credits (Cloudflare neurons) ------------------------
def credit_env(**kw):
    r = copy.deepcopy(REG3)
    r["accounts"]["a1"].update(limits=[{"unit": "credits", "amount": 100, "per": "day", "mode": "fixed"}],
                               credits_per_m_tokens={"p1-1": [20000, 100000], "p1-cheap": [2000, 10000]})
    r["models"]["cheap"] = {**r["models"]["small"], "model": "p1-cheap", "limits": []}
    r["models"]["new"] = {**r["models"]["small"], "model": "p1-unlisted", "limits": []}
    r["models"]["small"]["limits"] = []
    return Env(env=ENV3, reg=r, **kw)


def test_credits_are_counted_per_model_price_and_shared_by_the_account():
    e = credit_env()
    small, cheap, new = (cand(e, n) for n in ("small", "cheap", "new"))
    e.gate.record(small, 1500, "interactive", out_tokens=500)          # 1000 x 0.02 + 500 x 0.1 = 70
    left = e.gate.snapshot()[0]["rules"][0]
    assert (left["unit"], left["remaining"]) == ("credits", 30)
    assert not e.gate.check(small, 2000, "interactive").allowed        # about 56 more
    assert not e.gate.check(new, 2000, "interactive").allowed          # no listed price: counted at the highest
    assert e.gate.check(cheap, 2000, "interactive").allowed            # about 6
    assert "30 of 100 credits per day left" in e.gate.check(small, 2000, "interactive").reasons[0]


def test_capacity_in_credits_depends_on_the_model():
    from intello import capacity
    e = credit_env()
    f = capacity.forecast(e.store, e.gate, e.perf, 3600, 1000)
    assert f["by_model"]["small"]["calls"] == 3 and f["by_model"]["cheap"]["calls"] == 35
    assert f["by_provider"]["p1"]["calls"] == 35


def test_among_equal_tiers_the_cheaper_model_of_a_credit_account_goes_first():
    e = credit_env()
    _, t = e.submit(mode="interactive", providers=["p1"])
    e.run(e.cycle())
    assert view(e, t)["model_used"] == "cheap"


def test_a_used_up_free_allowance_is_asked_again_every_half_hour_and_teaches_no_pace():
    """Cloudflare counts the last 24 hours, not the day: refused at 00:33 UTC with half of the new day's allowance unused."""
    x = llmcall.classify(429, "You have used up your daily free allocation of 10,000 neurons.", {})
    assert x.kind == "rate_limit" and x.retry_after == 1800
    e = env3()
    small = cand(e, "small")
    for _ in range(4):
        e.gate.started(small, e.t[0])
        e.gate.record(small, 10, "idle", now=e.t[0])
        e.t[0] += 5
    for _ in range(3):                      # refused again and again: the wait stays the same
        e.gate.refused(small, x)
        assert not e.gate.check(small, 100, "interactive").allowed
        assert e.gate.pacer.state(small.key) == {"state": "normal"}
        e.t[0] += 1801
        assert e.gate.check(small, 100, "interactive").allowed
    assert llmcall.classify(403, "Model requires Workers Paid plan", {}).kind == "no_access"


def test_a_text_cut_off_far_below_the_limit_was_hidden_reasoning_and_teaches_headroom():
    """Gemini counts its reasoning inside max_tokens but reports only the visible text: 14 of 500, then cut."""
    for complete in (True, False):
        seen = []

        async def reply(c, messages, max_tokens):
            seen.append(max_tokens)
            cut = max_tokens < 1200
            return llmcall.CallResult("A text that" if cut else "A complete text.", 10, 14 if cut else 300, {}, cut)
        e = env3(caller=reply)
        for _ in range(2):
            _, t = e.submit(key=None, mode="interactive", models=["small"], max_attempts=1,
                            output={"format": "text", "max_tokens": 500, "complete": complete})
            e.run(e.cycle())
            assert view(e, t)["status"] == "done" and "truncated" not in view(e, t)["usage"]
        assert seen == ([2500, 2500] if complete else [500, 2500, 2500])    # learned once, then used from the first call


def test_an_overloaded_provider_costs_a_background_task_no_attempt():
    """Google's 503 "high demand, try again later" says nothing about the task."""
    calls = []

    async def reply(c, messages, max_tokens):
        calls.append(c.model.name)
        if len(calls) <= 5:
            raise llmcall.ProviderError("server", 503, "This model is currently experiencing high demand.")
        return llmcall.CallResult("A complete text.", 10, 10, {})
    e = env3(caller=reply)
    _, t = e.submit(mode="normal", max_attempts=2)
    for _ in range(60):
        e.run(e.cycle())
        e.t[0] += 60
        if view(e, t)["status"] == "done":
            break
    assert view(e, t)["status"] == "done" and view(e, t)["attempts"] == 1
    calls.clear()
    _, t = e.submit(key=None, mode="interactive", models=["small"], max_attempts=1)
    e.t[0] += 86400
    e.run(e.cycle())
    assert view(e, t)["status"] == "failed"               # somebody is waiting: say so


def test_learned_headroom_survives_a_restart_for_a_week():
    from intello import taskworker
    seen = []
    e = env3(caller=reasoner(1000, seen))

    def once():
        seen.clear()
        _, t = e.submit(key=None, mode="interactive", models=["small"], output={"format": "text", "max_tokens": 200})
        e.run(e.cycle())
        assert view(e, t)["status"] == "done"
        return [m for _, m in seen]

    def restart():
        e.worker = taskworker.Worker(e.store, e.gate, e.reg, reasoner(1000, seen), None, ENV3, perf=e.perf)
    assert once() == [200, 2200]
    restart()
    assert once() == [2200]
    e.t[0] += 8 * 86400                       # the model may have changed since: find out again
    restart()
    assert once() == [200, 2200]


def test_a_prefer_group_follows_the_model_that_does_the_work():
    """The pinned model never delivered (429 all day); another one did. The next task of the job must not wait again."""
    down = {"mid"}

    async def reply(c, messages, max_tokens):
        if c.model.name in down:
            raise llmcall.ProviderError("rate_limit", 429, "slow down", 250)
        return llmcall.CallResult("A complete text.", 10, 10, {})
    e = env3(caller=reply)
    kw = dict(group="book", affinity="prefer", affinity_wait_s=600, mode="interactive")

    def run(key, **more):
        _, t = e.submit(key=key, **kw, **more)
        for n in range(20):
            e.run(e.cycle())
            if view(e, t)["status"] == "done":
                return n * 60, view(e, t)["model_used"]
            e.t[0] += 60
    e.store.pin_group(e.client["client_id"], "book", "mid")
    waited, first = run("a")
    assert first != "mid" and waited >= 600
    e.gate.hold(cand(e, "mid"), e.t[0] + 300, "429")
    assert run("b") == (0, first)                                       # the group moved to the model that delivered
    down.clear()
    e.t[0] += 3600
    e.gate.hold(cand(e, first), e.t[0] + 5000, "429")
    assert run("c")[1] != first                                         # served elsewhere once...
    e.t[0] += 5001
    assert run("d")[1] == first                                         # ...a pin that has delivered stays


def test_a_group_moves_on_when_its_model_falls_below_min_quality():
    e = env3()
    kw = dict(kind="write", group="book", affinity="prefer", mode="interactive", min_quality=0.9)

    def run(key):
        _, t = e.submit(key=key, **kw)
        e.run(e.cycle())
        return view(e, t)["model_used"]
    first = run("a")
    for i in range(5):
        e.perf.record(first, 100, "ok", 1.0, 5, f"r{i}", "write")
        e.perf.feedback(f"r{i}", 0.4)
    second = run("b")
    assert second != first
    assert e.store.group_info(e.client["client_id"], "book")["pinned_model"] == second


def test_a_paused_worker_starts_nothing_new_for_two_minutes():
    e = env3()
    _, t = e.submit(mode="interactive")
    e.worker.pause()
    e.run(e.cycle())
    assert view(e, t)["status"] == "queued"
    e.t[0] += 121                                  # the restart never came: carry on
    e.run(e.cycle())
    assert view(e, t)["status"] == "done"


def test_json_gets_its_extra_room_at_once_and_keeps_the_stricter_retry():
    """A cut-off JSON answer is never usable, so the first call already has the room of the second one."""
    seen = []

    async def reply(c, messages, max_tokens):
        seen.append((c.model.name, max_tokens))
        if max_tokens < 1500:
            return llmcall.CallResult('{"a": ', 10, max_tokens, {}, True)
        return llmcall.CallResult("Sure! It is one." if len(seen) == 1 else '{"a": 1}', 10, 20, {})
    e = env3(caller=reply)
    _, t = e.submit(mode="interactive", max_attempts=1, output={"format": "json", "max_tokens": 1000})
    e.run(e.cycle())
    assert view(e, t)["status"] == "done" and seen == [("small", 3000), ("small", 3000)]


def test_a_long_answer_gets_more_time():
    """command-a-vision writes about 25 tokens a second: 3123 tokens took 119.6 s, just inside the old fixed 120 s."""
    e = env3()
    seen = []

    async def chat(*a, timeout=120, **k):
        seen.append(timeout)
        return llmcall.CallResult("A complete text.", 10, 10, {})
    old, llmcall.chat = llmcall.chat, chat
    try:
        for cap in (500, 4000):
            e.run(e.worker._default_caller(cand(e, "small"), [], cap))
    finally:
        llmcall.chat = old
    assert seen == [120, 200]


def test_json_wrapped_in_a_sentence_or_a_fence_is_used():
    from intello.taskworker import parse_output
    out = {"format": "json"}
    val = {"roles": {"1": "h1"}, "fixes": [{"i": 2, "to": "a } b"}]}
    raw = json.dumps(val, indent=1)
    for text in (raw, f"```json\n{raw}\n```", f"Here is the JSON you asked for:\n\n{raw}", f"Sure.\n```json\n{raw}\n```\nI fixed one word."):
        assert parse_output(text, out) == (True, {"json": val}), text
    for text in ("See [1] and [2] for the reasons why no JSON can be given here.", '{"a": 1', "No."):
        ok, why = parse_output(text, out)
        assert not ok and text[:20] in why                     # the error shows how the answer began


def test_a_model_that_never_gave_a_usable_answer_lets_untested_models_go_first():
    e = env3()
    for i in range(5):
        e.perf.record("small", 100, "empty", 40.0, 0, f"s{i}", "another-kind")
    assert e.perf.fitness("small", "write") == 0 and e.perf.fitness("mid", "write") is None
    assert used(e, prompt="new kind of work") == "mid"
    assert used(e, models=["small"], prompt="only this one is allowed") == "small"      # still never blocked
    e.perf.record("small", 100, "ok", 1.0, 5, "s9", "another-kind")
    e.t[0] += 61
    assert e.perf.fitness("small", "write") is None                                      # it can work: judged per kind again


def test_fitness_depends_on_the_input_size():
    e = env3()
    for i in range(17):
        e.perf.record("small", 3800, "ok", 1.0, 5, f"a{i}", "write")
        e.perf.record("mid", 3800 if i % 2 else 6000, "ok" if i % 4 else "invalid_output", 1.0, 5, f"m{i}", "write")
    for i in range(6):
        e.perf.record("small", 5900, "invalid_output", 1.0, 5, f"b{i}", "write")
    overall, short, long = (e.perf.fitness("small", "write", tokens=t) for t in (None, 3800, 5900))
    assert overall == 17 / 23 and short > 0.9 and long < 0.4
    assert abs(e.perf.fitness("small", "write", tokens=200) - overall) < 1e-9          # no runs of that size: the overall share
    assert used(e, prompt="x" * 11000) == "small"
    assert used(e, prompt="x" * 20000) == "mid"


def test_recent_scores_outweigh_a_long_good_past():
    """Live: a client began to check for a quote; the smallest model fell from 0.96 to 0.6 and kept its old average."""
    e = env3()
    for i in range(400):
        e.t[0] += 1
        e.perf.record("small", 2000 - i, "ok", 1.0, 5, f"s{i}", "write")
        e.perf.record("mid", 2000 - i, "ok", 1.0, 5, f"m{i}", "write")
        e.perf.feedback(f"s{i}", 0.96 if i < 300 else 0.6)
        e.perf.feedback(f"m{i}", 0.9)
    assert e.perf.fitness("small", "write") == pytest.approx(0.6)
    assert e.perf.quality("small", "write")["score"] == 0.6
    assert used(e, kind="write", prompt="a passage") == "mid"


def test_min_quality_is_checked_without_reading_every_run_of_the_model(monkeypatch):
    """Seen live: with 61,000 runs one check took 0.8 s, a pass 2 s, and other clients' work started at half its pace."""
    e = env3()
    for i in range(130):
        e.t[0] += 1
        e.perf.record("small", 1000, "ok", 1.0, 100, f"w{i}", "write")
        e.perf.feedback(f"w{i}", 0.2 if i < 30 else 0.9)         # only the latest 100 count
        e.perf.record("small", 1000, "ok", 1.0, 100, f"o{i}", "other")
    monkeypatch.setattr(e.perf, "_rows", lambda model: pytest.fail("read every run"))
    assert e.perf.quality("small", "write") == {"score": 0.9, "samples": 100, "margin": 0.0}
    assert e.perf.quality("small", "other") is None and e.perf.quality("mid", "write") is None
    with e.perf._db() as c:
        plan = c.execute("EXPLAIN QUERY PLAN SELECT score FROM runs WHERE model=? AND kind=? AND ts>?", ("small", "write", 0)).fetchone()
    assert "kind=?" in plan["detail"]                             # a rare kind of a busy model is found by index


OTPM = ('{"error":{"message":"Request too large for model `qwen/qwen3.8-27b` in organization `org_1` service tier `on_demand` on output '
        'tokens per minute (OTPM): Limit 1000, Requested 1496. The request\'s expected output tokens exceed the enforced limit; reduce '
        'max_tokens (or the prompt)","type":"tokens","code":"rate_limit_exceeded"}}')


def test_a_request_over_the_output_tokens_per_minute_goes_to_another_model_at_once():
    """Seen live at Groq: a 429 that no waiting cures; the task tried the same model for minutes."""
    assert llmcall.classify(429, OTPM, {}).kind == "too_large"
    assert llmcall.classify(429, "Rate limit reached on output tokens per minute (OTPM): Limit 1000, Used 435, Requested 975", {}).kind == "rate_limit"
    seen = []

    async def caller(c, messages, max_tokens):
        seen.append(c.model.name)
        if len(seen) == 1:
            raise llmcall.classify(429, OTPM, {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = env3(caller=caller)
    _, t = e.submit(mode="normal")
    e.run(e.cycle())
    e.run(e.cycle())
    assert view(e, t)["status"] == "done" and view(e, t)["attempts"] == 1 and seen[1] != seen[0]
    assert e.perf.ceiling(seen[0]) is None                        # says nothing about how long an input may be
    assert e.gate.check(cand(e, seen[0]), 100, "normal").allowed


def test_min_quality_needs_clear_evidence_not_one_weak_answer():
    """Live: 0.995 0.556 0.942 0.947 0.989 averages 0.886; at 0.9 the best model for the job was dropped over one chunk."""
    def score(e, model, scores):
        for i, s in enumerate(scores):
            e.perf.record(model, 100, "ok", 1.0, 5, f"{model}{i}", "write")
            e.perf.feedback(f"{model}{i}", s)

    def ok(scores):
        e = env3()
        score(e, "small", scores)
        _, t = e.submit(kind="write", min_quality=0.9)
        return e.store.static_ok(e.store.row(t["task_id"]), cand(e, "small"))
    assert ok([0.995, 0.556, 0.942, 0.947, 0.989])
    assert not ok([1.0, 0.19, 0.893, 0.992, 0.308])               # gpt-oss-20b on the same job: clearly too uneven
    assert not ok([0.8] * 5)                                     # steady and below
    assert not ok([0.995, 0.556, 0.942, 0.947, 0.75] * 8)         # with more scores the margin shrinks


def test_idle_leaves_room_for_the_demand_that_was_seen_not_a_fixed_share():
    """60 % always kept free means more than half of a rolling allowance is lost when nobody else wants it."""
    def idle_calls(demand):
        r = copy.deepcopy(REG3)
        r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"}]
        e = Env(env=ENV3, reg=r)
        c, n = cand(e, "small"), 0
        for _ in range(demand):
            e.gate.record(c, 10, "normal")
        while e.gate.check(c, 10, "idle").allowed:
            e.gate.record(c, 10, "idle")
            n += 1
        return n, e, c
    assert idle_calls(0)[0] == 73                                  # 20 reserved + 8 spare stay free
    assert idle_calls(20)[0] == 45                                 # 20 + 8 + 40 % of the 20 that others used
    n, e, c = idle_calls(60)
    assert n == 0 and e.gate.check(c, 10, "normal").allowed        # 20 + 8 + 24 kept, 40 are left: normal still runs
    n, e, c = idle_calls(0)
    assert "idle tasks wait until 28 are free" in e.gate.check(c, 10, "idle").reasons[0]


def test_untested_models_are_tried_by_one_task_in_five_when_a_proven_one_is_free():
    e = env3()
    for i in range(10):
        e.perf.record("mid", 100, "ok", 1.0, 5, f"m{i}", "write")
    got = {}
    for i in range(60):
        _, t = e.submit(kind="write", mode="interactive", key=None, prompt=f"text {i}")
        got[t["task_id"]] = "small" if e.store.next_for(cand(e, "small")) else "mid"      # small: never tried on this kind
        e.store.cancel(e.client["client_id"], t["task_id"])
    share = sum(m == "small" for m in got.values()) / len(got)
    assert 0.03 < share < 0.45
    assert all((m == "small") == tasks.explores(i) for i, m in got.items())
    e.gate.hold(cand(e, "mid"), e.t[0] + 3600, "429")
    _, t = e.submit(kind="write", mode="interactive", key=None)
    assert e.store.next_for(cand(e, "small"))                       # the proven one is not free: anyone may


# ---- a large backlog of one client ----------------------------------------
def _started(e, n, client):
    """Who gets the next n calls on `small`, when nothing else limits them."""
    got = []
    for _ in range(n):
        r = e.store.next_for(cand(e, "small"))
        e.store.claim(r["task_id"], cand(e, "small"))
        e.store.complete(r["task_id"], {"text": "x"}, {}, "small")
        got.append(r["client_id"] == client)
    return sum(got)


def test_a_backlog_neither_hides_nor_outranks_another_clients_tasks():
    e = env3()
    for i in range(150):                                                # more than one window of 100
        e.submit(key=f"a{i}", mode="idle")
    e.t[0] += 40 * 3600                                                 # the backlog has all the age it can get
    late = e.store.ensure_client("late")
    for i in range(40):
        e.store.submit(late, {**BODY, "key": f"b{i}", "mode": "idle"})
    n = _started(e, 40, "cl_late")
    assert 6 <= n <= 20                                                 # an old backlog leads, but does not take everything


def test_equal_backlogs_share_by_weight():
    e = env3()
    late = e.store.ensure_client("late")
    with e.store._db() as c:
        c.execute("UPDATE clients SET weight=3 WHERE client_id='cl_late'")
    for i in range(60):
        e.submit(key=f"a{i}", mode="idle")
        e.store.submit(late, {**BODY, "key": f"b{i}", "mode": "idle"})
    assert 26 <= _started(e, 40, "cl_late") <= 33                       # about 3 of 4


def test_lintellos_own_checks_take_only_a_trickle_from_a_busy_client():
    e = env3()
    own = e.store.ensure_client("custodian")
    for i in range(120):
        e.submit(key=f"a{i}", mode="idle", priority=60)
        e.store.submit(own, {**BODY, "key": f"b{i}", "mode": "idle", "priority": 0})
    assert 1 <= _started(e, 100, "cl_custodian") <= 4                   # with the weight of a real client: about 30


def test_order_is_interactive_then_normal_then_idle_whatever_the_age_and_use():
    e = env3()
    other = e.store.ensure_client("other")
    for i in range(60):
        e.submit(key=f"a{i}", mode="idle")
    e.t[0] += 40 * 3600
    _started(e, 30, "")
    e.submit(key="n", mode="normal")
    assert e.store.next_for(cand(e, "small"))["key"] == "n"             # the heavy user's own normal task before its idle ones
    e.store.submit(other, {**BODY, "key": "on", "mode": "normal"})
    e.submit(key="i", mode="interactive")
    assert e.store.next_for(cand(e, "small"))["key"] == "i"


def test_the_queue_query_stays_fast_with_a_large_backlog():
    import time
    e = env3()
    e.submit(key="seed", mode="idle", prompt="x" * 18000)
    with e.store._db() as c:
        row = dict(c.execute("SELECT * FROM tasks").fetchone())
        c.executemany(f"INSERT INTO tasks ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                      (list({**row, "task_id": f"tsk_{i:016x}", "key": f"k{i}"}.values()) for i in range(5000)))
    t = time.time()
    for _ in range(5):
        assert len(e.store._queued(T0 + 1)) == 100
    assert time.time() - t < 0.5                                        # was 0.3 s a pass at 5000 tasks, 2.3 s at 40000


def test_tasks_for_a_busy_model_do_not_hide_later_ones_for_a_free_model():
    e = env3()                                                          # 200 of 352 quality checks sat behind 152 others
    for i in range(120):
        e.submit(key=f"a{i}", mode="idle", models=["big"])
    e.t[0] += 1
    e.submit(key="b", mode="idle", models=["small"])
    e.gate.hold(cand(e, "big"), T0 + 86400, "429")
    assert e.store.next_for(cand(e, "small"))["key"] == "b"


def test_a_capped_client_gets_its_most_important_tasks_first():
    e = env3()
    e.store.set_limits(e.client["client_id"], {"idle_per_day": 1})
    e.submit(key="low", mode="idle", priority=10, models=["big"])
    e.submit(key="high", mode="idle", priority=90, models=["small"])
    assert [r["key"] for r in e.store._queued(T0 + 1)] == ["high"]


def test_a_pass_asks_a_closed_model_once_and_not_for_every_task():
    """416 waiting tasks x 81 models, most of them held or used up: a pass took so long that one account got 27 calls a minute."""
    e = env3()
    for i in range(50):
        e.submit(key=f"a{i}", mode="idle", prompt="x" * (100 + i))
    e.gate.hold(cand(e, "big"), T0 + 86400, "429")
    asked, real = [], e.store.removed_reason
    e.store.removed_reason = lambda r, c: asked.append(c.model.name) or real(r, c)
    with e.gate.one_pass():
        assert e.store.next_for(cand(e, "big")) is None and not asked
        assert e.store.next_for(cand(e, "small")) and asked


def test_after_two_empty_answers_a_task_waits_for_a_proven_model():
    e = env3()
    for i in range(6):
        e.perf.record("big", 100, "ok", 1, 50, f"tsk_{i}", "summary")
    _, t = e.submit(kind="summary", mode="idle")
    r = lambda: e.store.row(t["task_id"])
    e.gate.hold(cand(e, "big"), T0 + 600, "429")
    assert not e.store._unproven(r(), cand(e, "small"), T0)
    with e.store._db() as c:
        c.execute("UPDATE tasks SET excluded_models='[\"x\",\"y\"]'")
    assert e.store._unproven(r(), cand(e, "small"), T0) and not e.store._unproven(r(), cand(e, "big"), T0)
    e.gate.hold(cand(e, "big"), T0 + 86400, "429")                      # too far away: any model is better than none
    assert not e.store._unproven(r(), cand(e, "small"), T0)


def test_the_wait_for_a_proven_model_ends_even_when_its_pause_is_renewed_again_and_again():
    """qwen4-35b-a3b@nv, refused 26 times in a row, was always 'free within the hour': a normal task waited for it while four models were free."""
    e = env3()
    for i in range(6):
        e.perf.record("big", 100, "ok", 1, 50, f"tsk_{i}", "summary")
    waits = {}
    for mode in ("idle", "normal"):
        _, t = e.submit(kind="summary", mode=mode, key=mode)
        with e.store._db() as c:
            c.execute("UPDATE tasks SET excluded_models='[\"x\",\"y\"]'")
        r = e.store.row(t["task_id"])
        waits[mode] = []
        for at in range(0, 7200, 300):
            e.gate.hold(cand(e, "big"), T0 + at + 200, "429")
            if e.store._unproven(r, cand(e, "small"), T0 + at):
                waits[mode].append(at)
    assert max(waits["idle"]) == 3300 and max(waits["normal"]) == 300
    e.gate.hold(cand(e, "big"), T0 + 1700, "429")                       # not due before the wait of a normal task ends
    assert not e.store._unproven(r, cand(e, "small"), T0)


def test_a_busy_model_does_not_make_the_ledger_count_its_whole_history_again_and_again():
    """68,000 runs of one model were loaded for its ceiling every minute, and counted again for its fitness after every good answer: passes of
    several seconds, and NVIDIA got 25 calls a minute instead of 32."""
    e = env3()
    window = e.reg.models["big"].context_window
    for i in range(120):
        e.perf.record("big", int(window * (0.01, 0.06, 0.11)[i % 3]), "ok", 1, 50, f"a{i}", "summary")
    for i in range(30):
        e.perf.record("big", int(window * 0.52), "ok" if i % 3 == 0 else "empty", 1, 50, f"b{i}", "summary")
    e.perf._rows = lambda model: pytest.fail("every run was loaded")
    assert e.perf.ceiling("big") == int(window * 0.05) * 10              # the band where it starts to fail
    fit = e.perf.fitness("big", "summary", tokens=100)
    real, opened = e.perf._db, []
    e.perf._db = lambda: opened.append(1) or real()
    e.perf.record("big", 100, "ok", 1, 50, "c", "summary")
    assert e.perf.fitness("big", "summary", tokens=100) == fit and len(opened) == 1      # only the new run itself
    e.perf.record("big", 100, "empty", 1, 0, "d", "summary")
    assert e.perf.fitness("big", "summary", tokens=100) < fit            # a bad answer counts at once


def test_the_average_score_of_a_kind_is_worked_out_once_for_all_models_and_without_reading_every_run():
    """A new kind of task without scores: one pass scanned the whole table 74 times (2.7 s) for the same average."""
    e = env3()
    for m in ("small", "big"):
        for i in range(5):
            e.perf.record(m, 100, "ok", 1, 50, f"{m}{i}", "summary")
    e.perf.feedback("small0", 0.6)
    real, sql = e.perf._db, []

    @contextlib.contextmanager
    def traced():
        with real() as c:
            c.set_trace_callback(sql.append)
            yield c
    e.perf._db = traced
    assert e.perf.fitness("small", "summary") == e.perf.fitness("big", "summary") == 0.6
    avg = [q for q in sql if "AVG(score) FROM runs" in q]
    assert len(avg) == 1
    with real() as c:
        assert "USING COVERING INDEX runs_scored" in c.execute("EXPLAIN QUERY PLAN " + avg[0]).fetchone()[3]


def test_a_pass_looks_up_the_latency_of_a_model_once():
    e = env3()
    for i in range(20):
        e.submit(key=f"n{i}", mode="normal", prompt=f"p{i}")
        for m in ("small", "big"):
            e.perf.record(m, 100, "ok", 40 if m == "small" else 1, 50, f"{m}{i}", "summary")
    asked, real = [], e.perf.latency
    e.perf.latency = lambda m: asked.append(m) or real(m)
    with e.gate.one_pass():
        for c in e.reg.candidates(ENV3):
            e.store.next_for(c)
    assert asked and len(asked) == len(set(asked))


# ---- a client sizing its own work (issues #1 and #9) -----------------------
def test_a_client_can_cap_its_own_idle_calls_per_day():
    e = env3()
    cid = e.client["client_id"]
    assert e.store.set_limits(cid, {"idle_per_day": 3}) == {"idle_per_day": 3}
    for i in range(6):
        e.submit(key=f"a{i}", mode="idle")
    late = e.store.ensure_client("late")
    e.store.submit(late, {**BODY, "key": "b", "mode": "idle"})
    for _ in range(5):
        e.run(e.cycle())
        e.t[0] += 30
    done = lambda c: e.store.stats(c)["last_24h"].get("done", 0)
    assert done(cid) == 3 and done("cl_late") == 1                      # the ceiling is this client's own
    _, n = e.submit(key="n", mode="normal")
    e.run(e.cycle())
    assert e.store.row(n["task_id"])["status"] == "done"                # and only for idle work
    e.t[0] += 60
    q = e.store.list(cid, status="queued")[0]
    assert "your own ceiling of 3 idle tasks per day" in e.store.waiting(cid, q)
    e.store.set_limits(cid, {"idle_per_day": None})
    e.run(e.cycle())
    assert done(cid) > 4
    for bad in ({"idle_per_day": -1}, {"idle_per_day": True}, {"idle_per_day": "x"}, {"x": 1}, []):
        with pytest.raises(tasks.TaskError):
            e.store.set_limits(cid, bad)


def test_capacity_shows_a_clients_own_share_for_a_mode():
    from intello import capacity
    e = env3()
    f = lambda mode, **kw: capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0, mode=mode, client_id="cl_a", **kw)
    i, n, d = f("interactive"), f("normal"), f("idle")
    assert (i["totals"]["calls"], n["totals"]["calls"], d["totals"]["calls"]) == (300, 240, 216)       # all, less 20 %, less 28 %
    assert d["you"]["within_s"] == 3600 and d["you"]["done_last_hour"] == 0
    assert d["you"]["share"] == 1.0 and d["you"]["calls"] == 216
    e.store.submit(e.store.ensure_client("b"), {**BODY, "key": "b", "mode": "idle"})
    e.store.ensure_client("a")
    assert f("idle")["you"]["share"] == 0.5 and f("idle")["you"]["calls"] == 108
    e.store.set_limits("cl_a", {"idle_per_day": 20})
    assert f("idle")["you"]["calls"] == 20 and f("normal")["you"]["calls"] == 120
    for k in range(6):
        e.perf.record("big", 100, "empty", 1, 50, f"t{k}", "write")
    assert f("idle", min_tier="medium")["totals"]["calls"] == 144       # without `small`
    assert f("idle", kind="write")["totals"]["calls"] == 144            # `big` never gave an answer for this kind


def test_a_group_move_says_from_where_and_why():
    e = env3()
    cid = e.client["client_id"]
    e.store.pin_group(cid, "g", "mid")
    e.gate.hold(cand(e, "mid"), T0 + 600, "429")
    _, t = e.submit(group="g", affinity="prefer", affinity_wait_s=0, mode="interactive", models=["small", "mid"])
    e.run(e.cycle())
    v = view(e, t)
    assert v["pinned_model"] == "small" and v["pinned_model_moved"]["from"] == "mid"
    assert "had not delivered" in v["pinned_model_moved"]["reason"]
    assert e.store.group_info(cid, "g")["moved"]["from"] == "mid"
    again = tasks.TaskStore(e.reg, e.gate, e.store.db_path, e.store.clock, ENV3)
    assert again.group_info(cid, "g")["moved"]["from"] == "mid"         # kept over a restart
    e.store.pin_group(cid, "g", "big")                                  # the client's own choice is not a move
    assert e.store.group_info(cid, "g")["moved"] is None


def test_waiting_tasks_give_an_earliest_start():
    e = env3()
    e.gate.hold(cand(e, "small"), T0 + 600, "429")
    _, t = e.submit(mode="normal", models=["small"])
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert x["earliest_start"] == tasks.iso(T0 + 600)


def test_performance_per_kind_shows_latency_and_answer_size():
    e = env3()
    for i, (lat, n) in enumerate(((10, 100), (20, 200), (90, 300))):
        e.perf.record("small", 100, "ok", lat, 50, f"t{i}", "write", chars=n)
    e.perf.record("small", 100, "empty", 5, 50, "t9", "write", chars=0)
    k = e.perf.by_kind("small")["write"]
    assert (k["p50_latency_s"], k["p95_latency_s"], k["p50_answer_chars"], k["empty"]) == (20, 90, 200, 1)


def test_a_provider_can_set_request_defaults_for_all_its_models():
    r = copy.deepcopy(REG3)
    r["providers"]["p1"]["request_defaults"] = {"reasoning": {"max_tokens": 1000}, "a": 1}
    r["models"]["small"]["request_defaults"] = {"a": 2}
    e = Env(env=ENV3, reg=r)
    assert cand(e, "small").model.request_defaults == {"reasoning": {"max_tokens": 1000}, "a": 2}
    assert cand(e, "mid").model.request_defaults == {}


def test_explain_lists_what_every_call_for_a_task_got():
    async def caller(c, messages, max_tokens):
        return llmcall.CallResult("" if c.model.name == "small" else "fine", 10, max_tokens if c.model.name == "small" else 5, {})
    e = env3(caller=caller)
    _, t = e.submit(mode="interactive", output={"format": "text", "max_tokens": 50})
    e.run(e.cycle())
    e.run(e.cycle())
    x = e.store.explain(e.client["client_id"], t["task_id"])
    assert x["status"] == "done" and [(r["model"], r["outcome"]) for r in x["runs"]][0] == ("small", "empty")
    assert x["runs"][-1]["outcome"] == "ok" and x["runs"][-1]["model"] != "small" and x["runs"][0]["at"]


def test_a_long_poll_ends_at_once_when_a_restart_is_near():
    import time
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = env3()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf)
    e.worker.pause()
    t = time.time()
    r = TestClient(app).get("/api/v1/tasks/events?wait=30", headers={"X-Intello-Client": "a"})
    assert r.status_code == 200 and r.json()["events"] == [] and time.time() - t < 3


# ---- a daily limit the provider states itself -------------------------------
G429 = '''[{"error": {"code": 429, "message": "You exceeded your current quota. limit: 20, model: gemini", "status": "RESOURCE_EXHAUSTED",
 "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaMetric": "x/generate_content_free_tier_requests",
 "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaDimensions": {"model": "m", "location": "global"}, "quotaValue": "20"}]},
 {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "13982s"}]}}]'''


def test_a_refusal_that_states_the_daily_limit_is_read():
    x = llmcall.classify(429, G429, {})
    assert (x.kind, x.retry_after, x.daily_limit) == ("rate_limit", 13982, 20)
    minute = G429.replace("PerDay", "PerMinute").replace("13982s", "31.5s")
    y = llmcall.classify(429, minute, {})
    assert (y.kind, y.retry_after, y.daily_limit) == ("rate_limit", 31.5, None)
    assert llmcall.classify(429, "slow down", {"retry-after": "5"}).retry_after == 5
    assert llmcall.classify(429, G429.replace("limit: 20", "limit: 0"), {}).kind == "no_quota"


def test_lifting_a_hold_also_ends_the_pause_of_the_pacer():
    """Seen live: 13 holds lifted, and every model stayed blocked by the pause that began with the same refusal."""
    e = env3()
    small, mid = cand(e, "small"), cand(e, "mid")
    for c in (small, mid):
        e.gate.refused(c, llmcall.classify(429, "slow down", {"retry-after": "5000"}))
    assert e.gate.release(small.account.name, "small") == 1
    assert e.gate.check(small, 100, "interactive").allowed and not e.gate.check(mid, 100, "interactive").allowed
    e.gate.release(mid.account.name)
    assert e.gate.check(mid, 100, "interactive").allowed


def test_a_used_up_day_reported_just_after_the_reset_is_asked_again_soon():
    r = copy.deepcopy(REG3)                                             # 6 minutes after 00:00: it still counts the old day
    r["accounts"]["a1"]["limits"] = [{"unit": "credits", "amount": 10000, "per": "day", "mode": "fixed"}]
    e = Env(env=ENV3, reg=r)
    small, midnight = cand(e, "small"), T0 - T0 % 86400 + 86400
    no = lambda at: llmcall.ProviderError("rate_limit", 429, "daily free allocation", midnight + 86400 - at)
    e.t[0] = midnight + 360
    e.gate.refused(small, no(e.t[0]))
    e.t[0] += 130
    assert e.gate.check(small, 100, "interactive", e.t[0]).allowed
    e.t[0] = midnight + 6 * 3600                                        # later in the day it is true
    e.gate.refused(small, no(e.t[0]))
    e.t[0] += 3600
    assert not e.gate.check(small, 100, "interactive", e.t[0]).allowed


def test_a_stated_daily_limit_replaces_the_declared_one_and_is_no_pacing_failure():
    async def caller(c, messages, max_tokens):
        if c.model.name == "small":
            raise llmcall.classify(429, G429, {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = env3(caller=caller)
    _, t = e.submit(mode="interactive")
    e.run(e.cycle())
    e.run(e.cycle())
    small = cand(e, "small")
    assert e.store.row(t["task_id"])["model_used"] != "small" and e.store.row(t["task_id"])["status"] == "done"
    assert e.gate.held_until(small, e.t[0]) == pytest.approx(T0 + 13982, abs=5)
    assert e.gate.pacer.state(small.key, e.t[0])["state"] == "normal"
    rule = lambda g: [r for r, s in g._rules(small) if r.unit == "requests"][0]
    assert rule(e.gate).amount == 20 and rule(e.gate).mode == "rolling"
    from intello import quota
    assert rule(quota.Gate(e.reg, e.gate.db_path, e.gate.clock, ENV3)).amount == 20       # kept over a restart
    e.t[0] += 8 * 86400
    assert rule(e.gate).amount == 100                                                       # asked again after a week


def test_a_limit_shared_by_all_models_of_an_account_holds_the_account_until_the_reset():
    """Seen live: 23 refusals in ten minutes, one model after the other, for the same OpenRouter limit."""
    import time
    body = ('{"error":{"message":"Rate limit exceeded: free-models-per-day-high-balance. ","code":429,"metadata":{"headers":'
            '{"X-RateLimit-Limit":"1000","X-RateLimit-Remaining":"0","X-RateLimit-Reset":"%d"}}}}' % ((time.time() + 7200) * 1000))
    x = llmcall.classify(429, body, {})
    assert x.kind == "rate_limit" and x.account and x.retry_after == pytest.approx(7200, abs=5)
    y = llmcall.classify(429, '{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"m is temporarily rate-limited upstream"}}}', {})
    assert not y.account and y.retry_after is None                                          # that one is about the model
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"]["accounts"] = reg["models"]["small"]["accounts"]
    reg["models"]["mid"]["provider"] = reg["models"]["small"]["provider"]
    e = Env(env=ENV3, reg=reg)
    small, mid, big = cand(e, "small"), cand(e, "mid"), cand(e, "big")
    e.gate.refused(small, x)
    assert e.gate.held_until(mid) == e.gate.held_until(small) == pytest.approx(T0 + 7200, abs=5)
    assert e.gate.held_until(big) is None
    assert e.gate.pacer.state(small.key, e.t[0])["state"] == "normal"


def test_capacity_does_not_count_a_day_the_provider_says_is_used_up():
    from intello import capacity
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]
    e = Env(env=ENV3, reg=r)
    small = cand(e, "small")
    reset = e.gate.snapshot()[0]["rules"][0]["next_reset"]
    e.gate.refused(small, llmcall.ProviderError("rate_limit", 429, "", reset - T0, daily_limit=20))     # others used the same key
    f = lambda within: capacity.forecast(e.store, e.gate, e.perf, within, 1500, T0)["by_model"]["small"]["calls"]
    assert f(86400) == 20 and f(reset - T0 - 60) == 0           # only what comes after the reset


def test_yesterdays_limit_refused_just_after_the_reset_does_not_cost_the_new_day():
    """Google, 2026-12-26 08:00:00: a call 0.2 s after the reset was refused on the old day's count, with the wait until
    the next reset, a day away."""
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 500, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]
    e = Env(env=ENV3, reg=r)
    small = cand(e, "small")
    reset = e.gate.snapshot()[0]["rules"][0]["next_reset"]
    no = lambda at: llmcall.ProviderError("rate_limit", 429, "", reset + 86400 - at, daily_limit=500)
    e.gate.refused(small, no(reset + 0.2), now=reset + 0.2)
    assert e.gate.held_until(small, reset + 1) == pytest.approx(reset + 120, abs=1)
    e.gate.refused(small, no(reset + 3600), now=reset + 3600)
    assert e.gate.held_until(small, reset + 3601) == pytest.approx(reset + 86400, abs=1)


def test_an_untested_model_does_not_pin_a_group_while_a_proven_one_exists():
    """An experiment may cost one chunk, not the whole book."""
    e = env3()
    cid = e.client["client_id"]
    _, t = e.submit(key="a", kind="ocr", group="g", affinity="prefer", mode="interactive")
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store._pins[(cid, "g")] == "small"                         # nothing is proven yet: the first model it is
    for i in range(6):
        e.perf.record("mid", 100, "ok", 1, 50, f"x{i}", "ocr")
    _, t = e.submit(key="b", kind="ocr", group="h", affinity="prefer", mode="interactive")
    e.store.claim(t["task_id"], cand(e, "small"))
    e.store.complete(t["task_id"], {"text": "x"}, {}, "small")
    v = view(e, t)
    assert (cid, "h") not in e.store._pins and v["pinned_model"] is None and v["affinity_met"] is None
    _, t = e.submit(key="c", kind="ocr", group="h", affinity="prefer", mode="interactive")
    e.store.claim(t["task_id"], cand(e, "mid"))
    assert e.store._pins[(cid, "h")] == "mid" and view(e, t)["affinity_met"] is True
    e.store.pin_group(cid, "k", "big")                                   # a pin that never delivered moves to a proven model only
    for key, m, pin in (("d", "small", "big"), ("e", "mid", "mid")):
        _, t = e.submit(key=key, kind="ocr", group="k", affinity="prefer", affinity_wait_s=0, mode="interactive")
        e.store.claim(t["task_id"], cand(e, m))
        e.store.complete(t["task_id"], {"text": "x"}, {}, m)
        assert e.store._pins[(cid, "k")] == pin
    _, t = e.submit(key="f", kind="ocr", group="r", affinity="require", mode="interactive")
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store._pins[(cid, "r")] == "small"                         # `require` promises one model from the first task on


def test_every_failed_call_says_what_was_wrong():
    n = []

    async def caller(c, messages, max_tokens):
        n.append(1)
        if len(n) == 1:
            return llmcall.CallResult('{"a": 1,, "b"}', 10, 8, {})
        if len(n) == 2:
            raise llmcall.ProviderError("server", 500, "upstream broke")
        return llmcall.CallResult('{"a": 1}', 10, 5, {})
    e = env3(caller=caller)
    _, t = e.submit(mode="interactive", output={"format": "json", "max_tokens": 50})
    for _ in range(4):
        e.run(e.cycle())
        e.t[0] += 60
    runs = e.store.explain(e.client["client_id"], t["task_id"])["runs"]
    assert [r["outcome"] for r in runs] == ["invalid_output", "server", "ok"]
    assert "not valid JSON" in runs[0]["detail"] and "upstream broke" in runs[1]["detail"] and runs[2]["detail"] is None


def test_json_mode_is_used_for_objects_only_and_on_the_retry_of_a_broken_object():
    r = copy.deepcopy(REG3)
    r["models"]["small"]["json_mode"] = True
    seen, answers = [], []

    async def caller(c, messages, max_tokens, **kw):
        seen.append((c.model.name, kw.get("json_mode", False)))
        return llmcall.CallResult(answers.pop(0), 10, 5, {})

    def run(key, output, *texts):
        seen.clear()
        answers[:] = texts
        e = Env(env=ENV3, reg=r, caller=caller)
        _, t = e.submit(key=key, mode="interactive", models=["small"], output={"format": "json", "max_tokens": 50, **output})
        e.run(e.cycle())
        return view(e, t)["status"], [m for _, m in seen]
    assert run("a", {"schema": {"type": "object"}}, '{"a": 1}') == ("done", [True])
    assert run("b", {}, 'Looking at this, I need to {"a": 1,, }', '{"a": 1}') == ("done", [False, True])
    assert run("c", {}, 'Here: [1,, 2]', '[1, 2]') == ("done", [False, False])          # json mode cannot return a list
    assert run("d", {"schema": {"type": "array"}}, '[1]') == ("done", [False])


def test_a_kind_whose_answers_are_always_objects_gets_json_mode_from_the_first_call():
    """BrainyTiger, topic_claims: 21 of 60 answers had unescaped quotes; with json mode 10 of 10 were valid, without it 6."""
    r = copy.deepcopy(REG3)
    r["models"]["small"]["json_mode"] = True
    seen, answer = [], ['{"a": 1}']

    async def caller(c, messages, max_tokens, **kw):
        seen.append(kw.get("json_mode", False))
        return llmcall.CallResult(answer[0], 10, 5, {})
    e = Env(env=ENV3, reg=r, caller=caller)

    def ask(kind, **output):
        e.submit(key=f"k{len(seen)}", kind=kind, mode="interactive", models=["small"], output={"format": "json", "max_tokens": 50, **output})
        e.run(e.cycle())
        e.t[0] += 5
        return seen[-1]
    assert [ask("claims") for _ in range(6)] == [False] * 5 + [True]
    assert not ask("claims", schema={"type": "array"}) and not ask("other")     # a schema decides; each kind for itself
    answer[0] = "[1]"
    assert not ask("lists")
    answer[0] = '{"a": 1}'
    assert [ask("default") for _ in range(6)] == [False] * 6                    # no kind given: may be anything


def test_the_replacement_of_an_answer_scored_as_bad_goes_to_another_model():
    e = env3()
    cid = e.client["client_id"]

    def again(score, **kw):
        _, t = e.submit(key="k", mode="interactive", replace=True, **kw)
        e.run(e.cycle())
        first = e.store.row(t["task_id"])["model_used"]
        e.perf.feedback(t["task_id"], score)
        _, t = e.submit(key="k", mode="interactive", replace=True, **kw)
        return first, json.loads(e.store.row(t["task_id"])["excluded_models"])
    first, ex = again(0.3)
    assert ex == [first]
    assert again(0.9)[1] == []                                                  # a good answer replaced: any model
    assert again(0.3, models=["small"])[1] == []                                # no other model is allowed: the same one again


def test_a_limit_per_minute_keeps_only_two_calls_for_interactive_work():
    """NVIDIA: a third of its minute stayed empty for interactive calls that never came, while 200 tasks waited."""
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 50, "per": "minute", "mode": "rolling"}]
    left = {}
    for mode in ("normal", "idle"):
        e = Env(env=ENV3, reg=r)
        small = cand(e, "small")
        while e.gate.check(small, 10, mode).allowed:
            e.gate.started(small)
            e.gate.record(small, 10, mode)
        left[mode] = e.gate.snapshot()[0]["rules"][0]["remaining"]
        assert e.gate.check(small, 10, "interactive").allowed
    assert left["normal"] == 2 and left["idle"] == 5                    # idle starts while 8 % more are free, the call included


def test_the_interactive_reserve_of_a_fixed_window_shrinks_towards_the_reset():
    """What is still reserved at the reset is lost, so the reserve covers only the time that is left."""
    from intello import capacity
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]
    e = Env(env=ENV3, reg=r)
    small = cand(e, "small")
    reset = e.gate.snapshot()[0]["rules"][0]["next_reset"]

    def left_when_normal_stops(hours_to_go):
        e.t[0] = reset - hours_to_go * 3600
        while e.gate.check(small, 10, "normal").allowed:
            e.gate.record(small, 10, "normal")
        return e.gate.snapshot()[0]["rules"][0]["remaining"]
    assert left_when_normal_stops(12) == 10                              # half the day left: half of the 20
    d = e.gate.check(small, 10, "normal")
    assert "the last 10 are reserved" in d.reasons[0]
    assert d.wait_until == pytest.approx(reset - 0.45 * 86400, abs=60)   # one more is free when the reserve is down to 9
    e.t[0] = d.wait_until + 60
    assert e.gate.check(small, 10, "normal").allowed
    assert left_when_normal_stops(6) == 5
    f = lambda h: capacity.forecast(e.store, e.gate, e.perf, h * 3600, 1500, e.t[0], mode="normal")["by_model"]["small"]["calls"]
    assert f(5) == 0 and f(6.5) == 80                                    # nothing beyond the reserve now; then the new day less its reserve
    assert e.gate.check(small, 10, "interactive").allowed


def test_an_idle_task_is_told_when_the_shrinking_reserve_frees_a_call_not_the_reset():
    """Live: OpenRouter said 00:00 all evening while a call came free every few minutes."""
    r = copy.deepcopy(REG3)
    r["models"]["small"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]
    e = Env(env=ENV3, reg=r)
    small = cand(e, "small")
    reset = e.gate.snapshot()[0]["rules"][0]["next_reset"]
    e.t[0] = reset - 12 * 3600
    while (d := e.gate.check(small, 10, "idle")).allowed:
        e.gate.record(small, 10, "idle")
    assert "idle tasks wait" in d.reasons[0] and e.t[0] < d.wait_until < e.t[0] + 2 * 3600
    e.t[0] = d.wait_until - 60
    assert not e.gate.check(small, 10, "idle").allowed
    e.t[0] = d.wait_until + 60
    assert e.gate.check(small, 10, "idle").allowed


def test_json_is_asked_for_without_indentation():
    """An indented answer spent a sixth of its tokens on whitespace and was cut off at the limit."""
    from intello.taskworker import build_messages
    ask = lambda f: build_messages("p", None, {"format": f, "max_tokens": 10})[1]["content"]
    assert "no line breaks or indentation" in ask("json") and "indentation" not in ask("text")


def test_a_shared_slot_goes_to_the_higher_priority_task_of_any_model_on_the_account():
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"].update(provider="p1", accounts=["a1"])           # small and mid share the one slot of a1
    del reg["models"]["big"]
    e = Env(env=ENV3, reg=reg)
    _, idle = e.submit(kind="write", key=None, mode="idle", models=["small"])
    _, normal = e.submit(kind="write", key=None, mode="normal", models=["mid"], prompt="chunk")
    e.run(e.cycle())
    assert [e.store.row(t["task_id"])["status"] for t in (idle, normal)] == ["queued", "done"]
    e.run(e.cycle())
    assert e.store.row(idle["task_id"])["status"] == "done"


def test_a_model_does_not_pin_a_group_while_a_clearly_better_one_is_available():
    e = env3()
    for name, good in (("small", 6), ("mid", 9)):
        for i in range(10):
            e.perf.record(name, 100, "ok" if i < good else "invalid_output", 1.0, 5, f"{name}{i}", "write")
    group = dict(kind="write", key=None, group="book", affinity="prefer")
    e.store.slot_free = lambda c, idle=False: c.model.name != "mid"                    # mid is busy for a moment
    _, t = e.submit(**group)
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store.row(t["task_id"])["affinity_met"] is None               # small (0.6) serves the task but not the whole book
    _, t = e.submit(**group, prompt="2")
    e.store.claim(t["task_id"], cand(e, "mid"))
    assert e.store.row(t["task_id"])["affinity_met"] == 1
    # the better model has no quota for hours: the group is not left without a model
    e.gate.hold(cand(e, "mid"), e.t[0] + 7200, "429")
    _, t = e.submit(**{**group, "group": "book2"}, prompt="3")
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store.row(t["task_id"])["affinity_met"] == 1


def test_a_task_waits_a_little_for_a_good_model_instead_of_one_that_mostly_fails():
    e = env3()
    for i in range(10):
        e.perf.record("small", 100, "ok" if i < 3 else "invalid_output", 1.0, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 1.0, 5, f"m{i}", "write")
    e.store.slot_free = lambda c, idle=False: c.model.name != "mid"
    e.submit(kind="write", key=None, mode="normal", models=["small", "mid"])
    assert e.store.next_for(cand(e, "small")) is None
    e.t[0] += 200
    assert e.store.next_for(cand(e, "small"))                              # but not for long


def test_a_model_with_few_calls_left_does_not_pin_a_group_while_an_equal_has_plenty():
    reg = copy.deepcopy(REG3)
    reg["models"]["small"]["limits"] = [{"unit": "requests", "amount": 10, "per": "day", "mode": "rolling"}]
    e = Env(env=ENV3, reg=reg)
    for name, good in (("small", 10), ("mid", 9)):
        for i in range(10):
            e.perf.record(name, 100, "ok" if i < good else "invalid_output", 1.0, 5, f"{name}{i}", "write")
    group = dict(kind="write", key=None, group="book", affinity="prefer")
    _, t = e.submit(**group)
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store.row(t["task_id"])["affinity_met"] is None
    _, t = e.submit(**group, prompt="2")
    e.store.claim(t["task_id"], cand(e, "mid"))
    assert e.store.row(t["task_id"])["affinity_met"] == 1
    e.gate.hold(cand(e, "mid"), e.t[0] + 7200, "429")                      # no other model has room: better this one than none
    _, t = e.submit(**{**group, "group": "book2"}, prompt="3")
    e.store.claim(t["task_id"], cand(e, "small"))
    assert e.store.row(t["task_id"])["affinity_met"] == 1


def test_a_normal_task_also_waits_a_little_when_the_busy_model_is_clearly_better():
    e = env3()
    for i in range(10):
        e.perf.record("small", 100, "ok" if i < 6 else "invalid_output", 1.0, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 1.0, 5, f"m{i}", "write")
    e.store.slot_free = lambda c, idle=False: c.model.name != "mid"
    e.submit(kind="write", key="i", mode="idle", models=["small", "mid"])
    assert e.store.next_for(cand(e, "small"))                              # idle work: any usable model, volume counts
    e = env3()
    for i in range(10):
        e.perf.record("small", 100, "ok" if i < 6 else "invalid_output", 1.0, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 1.0, 5, f"m{i}", "write")
    e.store.slot_free = lambda c, idle=False: c.model.name != "mid"
    e.submit(kind="write", key="n", mode="normal", models=["small", "mid"])
    assert e.store.next_for(cand(e, "small")) is None
    e.t[0] += 200
    assert e.store.next_for(cand(e, "small"))


def test_a_normal_task_skips_a_model_that_became_very_slow():
    """laguna, 2026-12-28: 77 s an answer and most calls timed out, while a free model answered in 10 s."""
    def taken(mode, slow, fast_ok=10, waited=0):
        e = env3()
        for i in range(10):
            e.perf.record("small", 100, "ok", slow, 5, f"s{i}", "write")
            e.perf.record("mid", 100, "ok" if i < fast_ok else "invalid_output", 10.0, 5, f"m{i}", "write")
        e.submit(kind="write", key="n", mode=mode, models=["small", "mid"])
        e.t[0] += waited
        return bool(e.store.next_for(cand(e, "small")))
    assert not taken("normal", slow=77.0)
    assert taken("normal", slow=77.0, waited=21)                           # the fast one did not come: better slow than never
    assert taken("normal", slow=35.0)                                      # a small gain is not worth a scarcer call
    assert taken("normal", slow=77.0, fast_ok=7)                           # faster but worse
    assert taken("idle", slow=77.0)                                        # volume counts


def test_the_shared_slot_goes_to_a_much_faster_model_that_is_as_good():
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"].update(provider="p1", accounts=["a1"])           # small and mid share the one slot of a1
    del reg["models"]["big"]

    def first(slow, fast_ok=10):
        e = Env(env=ENV3, reg=reg)
        for i in range(10):
            e.perf.record("small", 100, "ok", slow, 5, f"s{i}", "write")
            e.perf.record("mid", 100, "ok" if i < fast_ok else "invalid_output", 2.0, 5, f"m{i}", "write")
        e.submit(kind="write", key=None, mode="idle")
        e.run(e.cycle())
        return e.calls[0]
    assert first(slow=40.0) == "mid" and first(slow=5.0) == "mid"         # twice as fast: the slot does twice the work
    assert first(slow=3.6) == "mid"                                       # NVIDIA, laguna 35 s and super-vl 20 s: half the work got done
    assert first(slow=2.8) == "small"                                      # not much slower: the smaller model, as before
    assert first(slow=40.0, fast_ok=7) == "small"                          # faster but worse


def test_a_shared_slot_waits_a_moment_for_the_much_faster_model_between_two_paced_calls():
    """NVIDIA, 2026-12-27: with 2 s between its calls the main model lost half the slots to one that needs twice as long."""
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"].update(provider="p1", accounts=["a1"])           # small and mid share the one slot of a1
    del reg["models"]["big"]

    def ran(wait, mode="idle", **kw):
        e = Env(env=ENV3, reg=reg)
        for i in range(10):
            e.perf.record("small", 100, "ok", 30.0, 5, f"s{i}", "write")
            e.perf.record("mid", 100, "ok", 10.0, 5, f"m{i}", "write")
        with e.gate._db() as c:                                             # mid may start again in `wait` seconds
            c.execute("INSERT INTO pacing (key, cap_interval, interval, last_call, last_change) VALUES ('a1/mid', 10, 10, ?, ?)",
                      (e.t[0] - 10 + wait, e.t[0]))
        e.submit(kind="write", key=None, mode=mode, **kw)
        e.run(e.cycle())
        early = list(e.calls)
        e.t[0] += wait + 0.1
        e.run(e.cycle())
        return early, e.calls
    assert ran(2) == ([], ["mid"])
    assert ran(6)[0] == ["small"]                                          # too long: the slot does not stay empty
    assert ran(2, models=["small"])[0] == ["small"]                        # a task that the faster model may not take
    assert ran(2, mode="interactive")[0] != []


@pytest.mark.parametrize("weak,runs", [(True, []), (False, ["mid"])])
def test_a_normal_task_waits_for_a_busy_model_only_when_the_free_one_is_known_to_be_weaker(weak, runs):
    """A new kind of task: one model had answered it, and 20 free ones without a record left it waiting for that one for 2 minutes."""
    e = env3()
    for i in range(10):
        e.perf.record("small", 100, "ok", 5.0, 5, f"s{i}", "claims")
        if weak:
            e.perf.record("mid", 100, "ok" if i < 6 else "invalid_output", 5.0, 5, f"m{i}", "claims")
    e.worker.busy["a1"] = 1                                                 # small is busy with a long call
    i = 0
    while tasks.explores((t := e.submit(kind="claims", mode="normal", models=["small", "mid"], key=f"k{i}")[1])["task_id"]):
        e.store.cancel(e.client["client_id"], t["task_id"])                 # one task in five tries a new model anyway
        i += 1
    e.run(e.cycle())
    assert e.calls == runs


def test_only_the_last_free_slot_waits_for_the_faster_model():
    """NVIDIA, 2026-12-27 21:28: laguna, one call every 2 s and 5 s each, filled three slots; four stayed empty for minutes."""
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"].update(provider="p1", accounts=["a1"])
    reg["accounts"]["a1"]["max_concurrency"] = 4                           # idle work may use three of them
    del reg["models"]["big"]
    e = Env(env=ENV3, reg=reg)
    for i in range(10):
        e.perf.record("small", 100, "ok", 5.0, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 10.0, 5, f"m{i}", "write")
    with e.gate._db() as c:                                                 # small may start again in 2 seconds
        c.execute("INSERT INTO pacing (key, cap_interval, interval, last_call, last_change) VALUES ('a1/small', 10, 10, ?, ?)",
                  (e.t[0] - 8, e.t[0]))
    for i in range(4):
        e.submit(kind="write", key=f"k{i}", mode="idle")
    e.worker.busy["a1"] = 1
    e.run(e.cycle())
    assert e.calls == ["mid"]                                               # two are free: one is left for small
    e.worker.busy["a1"] = 2
    e.run(e.cycle())
    assert e.calls == ["mid"]


def test_two_free_slots_in_one_pass_both_go_to_the_much_faster_model():
    """A model starts one call per pass; the second slot went to the slow model instead of to the next pass."""
    reg = copy.deepcopy(REG3)
    reg["models"]["mid"].update(provider="p1", accounts=["a1"])
    reg["accounts"]["a1"]["max_concurrency"] = 3                           # idle work may use two of them
    del reg["models"]["big"]
    e = Env(env=ENV3, reg=reg)
    for i in range(10):
        e.perf.record("small", 100, "ok", 10.0, 5, f"s{i}", "write")
        e.perf.record("mid", 100, "ok", 30.0, 5, f"m{i}", "write")
    for i in range(2):
        e.submit(kind="write", key=f"k{i}", mode="idle")
    e.run(e.cycle())
    assert e.calls == ["small"]
    e.run(e.cycle())
    assert e.calls == ["small", "small"]


def test_a_passing_server_error_does_not_prolong_a_learned_pace():
    e = env3()
    small = cand(e, "small")
    for _ in range(7):
        e.gate.record(small, 10, "idle")
        e.t[0] += 5
    e.t[0] = e.gate.failed(small, None, "429") + 1
    cap = e.gate.pacer.state(small.key)["safe_interval_s"]
    begun = e.t[0]
    for _ in range(40):
        e.gate.succeeded(small)
    e.t[0] = begun + 600
    e.t[0] = e.gate.failed(small, None, "HTTP 502") + 1                 # says nothing about our pace
    assert e.gate.pacer.state(small.key)["safe_interval_s"] == cap
    for _ in range(40):
        e.gate.succeeded(small)
    e.t[0] = begun + 901                                                  # 15 minutes after the refusal, not after the error
    e.gate.check(small, 10, "idle")
    assert e.gate.pacer.state(small.key)["safe_interval_s"] < cap


def test_a_model_that_only_times_out_on_a_kind_goes_last_for_a_day():
    e = env3()
    fit = lambda kind: (e.perf._fit.clear(), e.perf.fitness("small", kind))[1]
    for i in range(8):
        e.perf.record("small", 100, "ok", 5.0, 5, f"w{i}", "write")        # fine on short work
    for i in range(3):
        assert fit("extract") is None
        e.perf.record("small", 9000, "timeout", None, 0, f"x{i}", "extract")
    assert fit("extract") == 0 and fit("write") > 0.9
    e.t[0] += 86401
    assert fit("extract") is None                                          # tried again the next day
    for i in range(4):
        e.perf.record("small", 9000, "ok" if i == 0 else "timeout", None, 5, f"y{i}", "extract")
    assert fit("extract") is None                                          # it can do it: a slow hour, not a limit


def test_a_model_that_has_just_become_slow_is_seen_as_slow():
    e = env3()
    for i, s in enumerate([8.0] * 60 + [50.0] * 20):                       # as laguna on 2026-12-26: a fast morning, then slow
        e.perf.record("small", 100, "ok", s, 5, f"s{i}", "write")
    assert e.perf.latency("small")["p50_s"] == 50.0


def test_the_last_of_several_slots_is_kept_for_normal_and_interactive_tasks():
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"]["max_concurrency"] = 2
    reg["models"] = {"small": reg["models"]["small"]}
    e = Env(env=ENV3, reg=reg)
    hold = asyncio.Event()

    async def slow(c, messages, max_tokens):
        await hold.wait()
        return llmcall.CallResult("ok", 5, 5, {})
    e.worker.caller = slow
    idle = [e.submit(key=None, mode="idle", prompt=f"i{i}")[1]["task_id"] for i in range(3)]

    async def go():
        await e.worker.tick()
        await e.worker.tick()
        running = [e.store.row(i)["status"] for i in idle]
        normal = e.submit(key=None, mode="normal", prompt="chunk")[1]["task_id"]
        await e.worker.tick()
        started = e.store.row(normal)["status"]
        hold.set()
        await e.worker.drain()
        return running, started
    running, started = e.run(go())
    assert sorted(running) == ["queued", "queued", "running"] and started == "running"


def test_a_pass_reads_the_quota_once_however_many_tasks_wait():
    """Seen live: 35 waiting tasks kept a whole core busy, and requests waited up to 9 s."""
    import contextlib

    def reads(n):
        e = env3()
        for i in range(n):
            e.submit(key=None, mode="idle", prompt="x" * (10 + 40 * i))
        for m in ("small", "mid", "big"):
            for _ in range(100):
                e.gate.record(cand(e, m), 10, "idle")                      # nothing left: every task waits
        count, real = [0], (e.gate._db, e.gate.pacer._db)

        def counted(db):
            @contextlib.contextmanager
            def inner():
                count[0] += 1
                with db() as c:
                    yield c
            return inner
        e.gate._db, e.gate.pacer._db = map(counted, real)
        e.run(e.worker.tick())
        assert not e.worker.busy or not any(e.worker.busy.values())
        return count[0]
    few, many = reads(2), reads(30)
    assert few and many <= few + 5


def test_two_names_of_one_model_share_one_allotment():
    """Google serves gemini-2.5-flash from the daily calls of gemini-3.5-flash-lite."""
    from intello import capacity
    r = copy.deepcopy(REG3)
    day = [{"unit": "requests", "amount": 10, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]
    r["models"]["small"]["limits"] = r["models"]["mid"]["limits"] = day
    r["models"]["mid"].update(provider="p1", accounts=["a1"], quota_of="small")
    e = Env(env=ENV3, reg=r)
    small, mid = cand(e, "small"), cand(e, "mid")
    day_calls = lambda: capacity.forecast(e.store, e.gate, e.perf, 3600, 1500, T0)["by_provider"]["p1"]["calls"]
    assert day_calls() == 10                                            # not 20
    for c in (small, mid, mid):
        e.gate.record(c, 100, "interactive")
    assert {x["model"]: x["rules"][0]["used"] for x in e.gate.snapshot() if x["account"] == "a1"} == {"small": 3, "mid": 3}
    e.gate.hold(mid, T0 + 500, "model_gone")                            # one name can be retired while the other works
    assert e.gate.held_until(small) is None and e.gate.held_until(mid)
    e.gate.release("a1", "mid")
    e.gate.refused(mid, llmcall.ProviderError("rate_limit", 429, "", 5000, daily_limit=10))
    assert e.gate.held_until(small) == e.gate.held_until(mid) == T0 + 5000
    assert e.gate.release("a1", "mid") == 1 and e.gate.held_until(small) is None


def test_quota_of_must_name_a_model_with_the_same_provider():
    r = copy.deepcopy(REG3)
    r["models"]["mid"]["quota_of"] = "nope"
    with pytest.raises(ValueError, match="quota_of"):
        Env(env=ENV3, reg=r)


def test_a_hung_call_to_a_fast_model_is_given_up_early():
    """Seen live: an answer normally takes 3 s, and one call in thirty blocked the account for 120 s."""
    e = env3()
    small, big = cand(e, "small"), cand(e, "big")
    limit = lambda c, n=1000: e.worker._time_limit(c, n)
    assert limit(small) == 120                                          # nothing is known yet
    for i in range(20):
        e.perf.record("small", 100, "ok", 3.0, 300, f"s{i}", "write")
        e.perf.record("big", 100, "ok", 25.0, 300, f"b{i}", "write")
    assert limit(small) == 30                                           # ten times its slow answers
    assert limit(small, 4000) == 80                                     # a long answer: twice the time it needs at its usual speed
    assert limit(big) == 120 and limit(big, 4000) == 200                # a slow model keeps the full time
    e.gate.failed(small, None, "timeout")
    assert limit(small) == 120                                          # perhaps it is slow now, not hung: the next call may take its time
    e.gate.succeeded(small)
    assert limit(small) == 30


def test_a_learned_pace_counts_from_the_start_of_a_call_and_not_from_its_answer():
    """Seen live: an answer frees a slot and blocked the good model for the next 2.2 s, so a slow model took the slot for 30-70 s."""
    e = env3()
    small = cand(e, "small")
    for _ in range(7):
        e.gate.record(small, 10, "idle")
        e.t[0] += 5
    e.t[0] = e.gate.failed(small, None, "429")
    pace = e.gate.pacer.state(small.key)["current_interval_s"]
    assert pace > 11
    real, starts = e.worker.caller, []

    async def slow(c, messages, max_tokens):
        starts.append(e.t[0])
        e.t[0] += 9                                                     # each answer takes 9 s
        return await real(c, messages, max_tokens)
    e.worker.caller = slow
    for i in range(3):
        e.submit(models=["small"], mode="normal", key=f"k{i}")
    e.run(e.cycle())
    assert len(starts) == 1
    e.t[0] = starts[0] + pace - 1
    e.run(e.cycle())
    assert len(starts) == 1                                             # still too soon after the start
    e.t[0] = starts[0] + pace + 0.1
    e.run(e.cycle())
    assert len(starts) == 2                                             # though the answer came only 2 s ago


def test_one_hung_call_does_not_slow_an_account_down_but_two_in_a_row_do():
    """Seen live: 12 of 13 hangs were alone, the next call answered normally; each cost a pause and a lower speed."""
    e = env3()
    small = cand(e, "small")
    state = lambda: e.gate.pacer.state(small.key)
    for _ in range(5):
        e.gate.record(small, 10, "interactive")
        e.t[0] += 5
    e.gate.failed(small, None, "timeout")
    assert state()["state"] == "normal" and not state()["safe_interval_s"] and state()["failures_in_a_row"] == 1
    assert e.gate.check(small, 10, "interactive").allowed
    e.gate.succeeded(small)
    e.gate.failed(small, None, "timeout")
    assert e.gate.check(small, 10, "interactive").allowed                    # alone again
    e.gate.failed(small, None, "timeout")
    assert state()["state"] == "cooling" and not e.gate.check(small, 10, "interactive").allowed
    e.gate.failed(cand(e, "mid"), None, "HTTP 503")                     # an error that the provider states is believed at once
    assert e.gate.pacer.state(cand(e, "mid").key)["state"] == "cooling"


def test_after_a_pause_for_hung_calls_one_call_goes_first():
    """qwen on NVIDIA, 2026-12-28: after each pause 5 to 9 calls started together and hung for 2 minutes each."""
    e = env3()
    small = cand(e, "small")
    ok = lambda mode="idle": e.gate.check(small, 10, mode).allowed
    e.gate.failed(small, None, "timeout")
    e.gate.started(small)
    assert ok()                                                          # a lone hang changes nothing
    e.t[0] = e.gate.failed(small, None, "timeout") - 1                    # the second one: a pause
    e.gate.succeeded(small)                                              # a call from before the pause: slow, but answered
    e.t[0] += 2
    assert ok()
    e.gate.started(small)
    assert not ok() and not ok("normal") and ok("interactive")          # the others wait for this one
    e.gate.succeeded(small)
    assert ok()                                                          # answered: back to normal
    e.gate.failed(small, None, "timeout")
    e.t[0] = e.gate.failed(small, None, "timeout") + 1
    e.gate.started(small)
    assert not ok()
    e.t[0] += 121                                                        # its result got lost (a restart): the next one goes
    assert ok()


def test_a_task_whose_call_hung_is_tried_again_at_once():
    """Seen live: 33 tasks waited 32 to 83 s after a hang. And over a week 13 of 103 second tries on the same model hung
    again, 2 minutes each, but only 2 of 170 on another one."""
    e = env3()
    calls = []

    async def caller(cand, messages, max_tokens, **kw):
        calls.append(cand.model.name)
        if len(calls) in hang:
            raise llmcall.ProviderError("network", 0, "ReadTimeout")
        return llmcall.CallResult("An answer.", 50, 10, {})
    e.worker.caller = caller
    hang = {1}
    _, t = e.submit(key="a", mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "queued" and calls == ["small"]
    e.run(e.cycle())                                                    # no time has passed
    assert e.store.row(t["task_id"])["status"] == "done" and calls == ["small", "mid"]
    calls.clear()
    e.gate.succeeded(cand(e, "small"))                                  # else the next hang is its second in a row: a pause
    _, t = e.submit(key="g", mode="interactive", group="book", affinity="prefer")
    e.run(e.cycle())
    e.run(e.cycle())
    assert calls == ["small", "small"]                                  # a group keeps its model
    calls.clear()
    hang = {1, 2}
    _, t = e.submit(key="b", mode="interactive", models=["small"])      # no other model may take it
    e.run(e.cycle())
    e.run(e.cycle())
    e.run(e.cycle())
    r = e.store.row(t["task_id"])
    assert r["status"] == "queued" and calls == ["small", "small"]      # the second hang waits
    assert r["retry_at"] > T0


def test_the_scheduler_reacts_at_once_to_a_new_task_and_a_freed_slot(monkeypatch):
    """Measured: 1.6 s of a 3.2 s interactive answer was waiting for the next scheduler pass."""
    import asyncio
    import time
    from fastapi import FastAPI
    from intello import taskworker
    from httpx import ASGITransport, AsyncClient
    from intello.routes import task_routes
    monkeypatch.setattr(taskworker, "TICK_S", 30)
    e = env3()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf)

    async def go():
        loop = asyncio.create_task(e.worker.run_forever())
        await asyncio.sleep(0.1)                                        # the first pass is over, the next one is 30 s away
        t0 = time.monotonic()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t", headers={"X-Intello-Client": "a"}) as c:
            for i in range(3):                                          # one account: the second needs the slot of the first
                r = await c.post("/api/v1/tasks", json={"kind": "k", "prompt": f"p{i}", "mode": "interactive", "models": ["small"]})
                assert r.status_code == 202, r.text

        def done():
            with e.store._db() as db:
                return db.execute("SELECT COUNT(*) FROM tasks WHERE status='done'").fetchone()[0]
        while done() < 3 and time.monotonic() - t0 < 5:
            await asyncio.sleep(0.02)
        loop.cancel()
        return done(), time.monotonic() - t0
    n, took = e.run(go())
    assert n == 3 and took < 3


def test_an_interactive_call_gives_up_on_a_hang_sooner(monkeypatch):
    """Measured: one of 15 interactive answers took 44 s because its first call hung. Somebody is waiting for it."""
    import asyncio
    e = env3()
    for i in range(20):
        e.perf.record("small", 100, "ok", 2.0, 300, f"s{i}", "write")
    assert e.worker._time_limit(cand(e, "small"), 1000) == 30
    assert e.worker._time_limit(cand(e, "small"), 1000, "interactive") == 10
    assert e.worker._time_limit(cand(e, "big"), 1000, "interactive") == 120        # not known: the full time
    monkeypatch.setattr(e.worker, "_time_limit", lambda *a: 0.05)
    calls = []

    async def caller(c, messages, max_tokens, **kw):
        calls.append(c.model.name)
        if len(calls) == 1:
            await asyncio.sleep(5)
        return llmcall.CallResult("An answer.", 50, 10, {})
    e.worker.caller = caller
    _, t = e.submit(mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "queued"
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "done" and len(calls) == 2


def test_refusals_in_a_row_do_not_slow_the_learned_pace_further(tmp_path):
    from intello import pacer
    p = pacer.Pacer(str(tmp_path / "p.db"), clock=lambda: 0, rng=lambda: 0)
    now = 1000.0
    p.failure("k", [now - 10 * i for i in range(5, 0, -1)], None, "429", now)
    safe = p.state("k", now)["safe_interval_s"]
    assert round(safe, 1) == round(10 / 0.85, 1)
    for _ in range(4):                                   # still refused at the first call after each pause: no new evidence
        now = p.state("k", now)["cooldown_until"] + 1
        p.failure("k", [now], None, "429", now)
    assert p.state("k", now)["safe_interval_s"] == safe
    now = p.state("k", now)["cooldown_until"] + 1
    p.success("k", now)
    now += 30
    p.failure("k", [now - 30, now], None, "429", now)    # it worked, then failed at the slower pace: that is evidence
    assert p.state("k", now)["safe_interval_s"] > safe


def test_the_pace_never_drops_below_one_call_an_hour(tmp_path):
    from intello import pacer
    p = pacer.Pacer(str(tmp_path / "p.db"), clock=lambda: 0, rng=lambda: 0)
    now = 1000.0
    for _ in range(30):
        p.failure("k", [now - 50, now], None, "429", now)
        now = p.state("k", now)["cooldown_until"] + 1
        p.success("k", now)
        now += 60
    assert p.state("k", now)["current_interval_s"] <= 3600


def test_a_limit_survives_refusals_in_a_row_and_can_still_relax(tmp_path):
    """Refused again right after a pause: the pace that failed before stays known, so the limit can relax later."""
    from intello import pacer
    t = [1000.0]
    p = pacer.Pacer(str(tmp_path / "p.db"), clock=lambda: t[0], rng=lambda: 0)
    p.failure("a/m", [980.0, 990.0, 1000.0])
    before = p.state("a/m")["failed_at_interval_s"]
    t[0] = p.state("a/m")["cooldown_until"] + 1
    p.failure("a/m", [t[0]])
    assert p.state("a/m")["failed_at_interval_s"] == before == 10.0
    t[0] = p.state("a/m")["cooldown_until"] + 1
    for _ in range(40):
        p.success("a/m")
        t[0] += 60
    assert p.check("a/m", "idle")[0]
    # a row written before this rule: a limit without the pace that failed is forgotten, not an error
    with p._db() as c:
        c.execute("INSERT INTO pacing (key, cap_interval, interval, last_change) VALUES ('b/m', 10, 10, 0)")
    assert p.check("b/m", "idle") == (True, None, "") and p.state("b/m") == {"state": "normal"}


def test_ping_says_so_when_the_worker_no_longer_completes_a_pass(monkeypatch):
    import asyncio
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello import taskworker
    from intello.routes import task_routes
    monkeypatch.setattr(taskworker, "TICK_S", 0.01)
    monkeypatch.setattr(taskworker, "WAKE_GAP_S", 0)
    e = env3()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    ping = lambda: TestClient(app).get("/api/v1/ping").json()

    async def broken():
        raise TypeError("one bad row")

    async def go():
        loop = asyncio.create_task(e.worker.run_forever())
        await asyncio.sleep(0.1)
        e.t[0] += 3600                                       # a long time, but the passes go on
        await asyncio.sleep(0.1)
        before = ping()
        e.worker.tick = broken
        e.t[0] += taskworker.STALLED_S + 1
        await asyncio.sleep(0.1)
        loop.cancel()
        return before, ping()
    before, after = e.run(go())
    assert before["ok"] is True and "problem" not in before
    assert after["ok"] is False and "no complete worker pass" in after["problem"]


def test_a_server_error_of_a_model_pauses_it_but_teaches_no_slower_pace():
    """'High demand' comes at any pace of ours: only a refusal (429) says that we asked too much."""
    e = env3()
    small = cand(e, "small")
    state = lambda: e.gate.pacer.state(small.key)

    def calls_then(reason):
        for _ in range(4):
            e.gate.record(small, 100, "idle")
            e.t[0] += 5
        e.gate.failed(small, None, reason)
    calls_then("HTTP 503")
    assert state()["state"] == "cooling" and state()["safe_interval_s"] is None
    e.t[0] = state()["cooldown_until"] + 1
    e.gate.succeeded(small)
    calls_then("429")
    learned = state()["safe_interval_s"]
    assert learned
    e.t[0] = state()["cooldown_until"] + 1
    e.gate.succeeded(small)
    calls_then("HTTP 503")
    assert state()["safe_interval_s"] == learned and state()["state"] == "cooling"


def test_a_large_rolling_limit_keeps_a_few_requests_for_interactive_not_a_fifth():
    """Seen live: 400 of 2000 calls a day were kept for interactive calls that never came, and a rolling window never
    gives them back."""
    from intello import capacity

    def left(amount, mode, n, per="day"):
        r = copy.deepcopy(REG3)
        r["models"]["small"]["limits"] = [{"unit": "requests", "amount": amount, "mode": "rolling", "per": per}]
        e = Env(env=ENV3, reg=r)
        c = cand(e, "small")
        with e.gate._db() as db:
            db.executemany("INSERT INTO usage (account, model, ts, tokens, mode, credits) VALUES (?,?,?,?,?,?)",
                           [(c.account.name, c.quota_model, e.t[0] - 3000 + i, 1, "idle", 0) for i in range(amount - n)])
        kept = capacity._kept(e.gate, c, e.gate._rules(c)[-1][0], e.gate._rules(c)[-1][1], mode, e.t[0])
        return e.gate.check(c, 10, mode).allowed, round(kept * amount)
    assert left(2000, "normal", 50) == (True, 40) and left(2000, "normal", 40) == (False, 40)
    assert left(2000, "idle", 210) == (True, 200) and left(2000, "idle", 190) == (False, 200)      # and 8 % to spare
    assert left(110, "idle", 18, "hour") == (True, 17) and left(110, "idle", 16, "hour") == (False, 17)      # an hour: eight
    assert left(100, "normal", 21) == (True, 20) and left(100, "normal", 20) == (False, 20)        # a small limit: a fifth


def test_only_the_free_models_of_providers_that_also_sell_some_are_configured():
    from intello import registry
    reg = registry.load()
    got = {(m.provider, m.model_id) for m in reg.models.values() if m.provider in ("agnes", "zai", "merkium", "aethercomputee", "tokenharbor", "requesty", "freeinference", "vaaya", "uncensoredlabs", "malibu")}
    assert got == {("agnes", "agnes-3.0-flash"), ("zai", "glm-4.7-flash"), ("zai", "glm-4.5-flash"), ("merkium", "charon-1.2"), ("merkium", "neptune-1.1"), ("tokenharbor", "deepseek-v4.1-flash:free"),
                   ("requesty", "nvidia/nemotron-3-ultra-550b-a55b"), ("freeinference", "glm-5.3-flash"), ("vaaya", "deepseek/deepseek-v4.1-flash:free"),
                   ("uncensoredlabs", "muse-glimmer-1.5-abliterated:free"), ("malibu", "gpt-6-luna-free"),
                   *(("aethercomputee", m) for m in ("glm-5.4", "glm-5.3-flash", "deepseek-v4.1-flash", "mimo-2.6-flash"))}


def test_a_model_is_not_offered_from_the_day_its_provider_replaces_it(monkeypatch):
    from intello import registry
    reg = registry.load()
    name = "gemma-4-12b@munito"
    offered = lambda: name in {c.model.name for c in reg.candidates({"MUNITO_API_KEY": "k"})}
    monkeypatch.setattr(registry, "_today", lambda: "2027-01-04")
    assert offered()
    monkeypatch.setattr(registry, "_today", lambda: "2027-01-05")
    assert not offered()


def test_a_free_better_model_is_left_one_task_not_the_whole_queue():
    """NVIDIA, 2026-12-28: with 20 summaries queued its main model stood aside for a better one that takes one at a time."""
    def ran(n, **reg_change):
        reg = copy.deepcopy(REG3)
        reg["models"]["mid"].update(reg_change)
        e = Env(env=ENV3, reg=reg)
        seed(e, "small", score=0.5)
        seed(e, "mid", score=0.95)
        for i in range(n):
            e.submit(kind="write", key=f"k{i}", mode="idle", models=["small", "mid"])
        s = e.store
        return s.next_for(cand(e, "small")), [r["task_id"] for r in sorted(s._queued(e.t[0]), key=lambda r: r["queued_at"])]
    assert ran(1)[0] is None                                                # the only task is for the better model
    row, ids = ran(3)
    assert row["task_id"] == ids[1]                                         # it can take the first one only
    assert ran(3, provider="p1", accounts=["a1"])[0] is None                # one account, one shared slot: the better model uses it


def test_refusals_of_a_busy_service_do_not_make_the_pause_after_another_failure_longer(tmp_path):
    """NVIDIA, 2026-12-28: laguna, refused 65 times among good answers, was paused for an hour by a single 502."""
    from intello import pacer
    p = pacer.Pacer(str(tmp_path / "p.db"), clock=lambda: 0, rng=lambda: 0)
    now = 1000.0
    for _ in range(20):
        assert p.failure("k", [], None, "429", now, pace=False) == now + 30
        now += 60
        p.success("k", now)
    assert p.failure("k", [], None, "HTTP 500", now, pace=False) == now + 30
    now += 60
    assert p.failure("k", [], None, "HTTP 500", now, pace=False) == now + 60    # these do count


def test_a_limit_per_minute_counts_calls_when_they_start_and_not_when_they_are_answered():
    """NVIDIA, 2026-12-28: with 20 calls under way 43 started within a minute (it allows 40, we 36), and it refused omni."""
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"].update(max_concurrency=30, limits=[{"unit": "requests", "amount": 10, "mode": "rolling", "per": "minute"}])
    e = Env(env=ENV3, reg=reg)
    small = cand(e, "small")
    allowed = lambda: e.gate.check(small, 10, "interactive").allowed
    e.t[0] += 61                                                            # the gate has seen a whole minute
    for _ in range(10):
        assert allowed()
        e.gate.started(small)
        e.t[0] += 1
    assert not allowed()                                                    # none is answered yet, or ever: the provider counts them
    e.t[0] += 51
    assert allowed()
    e.t[0] += 60
    for _ in range(10):
        e.gate.record(small, 10, "idle")                                    # the late answers use up nothing now
    assert allowed()


def test_a_refusal_below_the_limit_of_the_whole_account_teaches_no_slower_pace():
    """NVIDIA, 2026-12-28: 13 refusals at 21 to 33 calls a minute (it allows 40), most of models called once or twice a minute."""
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"].update(max_concurrency=30, limits=[{"unit": "requests", "amount": 20, "mode": "rolling", "per": "minute"}])

    def refused_after(n):
        e = Env(env=ENV3, reg=reg)
        small = cand(e, "small")
        e.t[0] += 61
        for _ in range(n):
            e.gate.started(small)
            e.gate.record(small, 10, "idle")
            e.t[0] += 2
        e.gate.failed(small, None, "429")
        return e.gate.pacer.state(small.key)
    assert refused_after(10)["state"] == "cooling" and refused_after(10)["safe_interval_s"] is None     # a pause, no slower pace
    assert refused_after(19)["safe_interval_s"]                             # at the limit: we may be too fast

    e = Env(env=ENV3, reg=reg)                                              # nor when it held a learned pace and has not answered lately
    small = cand(e, "small")
    e.t[0] += 61
    with e.gate._db() as c:
        c.execute("INSERT INTO pacing (key, cap_interval, interval, last_call, last_change) VALUES ('a1/small', 4, 8, ?, ?)", (e.t[0], e.t[0]))
    e.gate.started(small)
    e.gate.failed(small, None, "429")
    assert e.gate.pacer.state(small.key)["safe_interval_s"] == 4            # was 9.4


def test_the_first_minute_after_a_restart_counts_earlier_answers_and_new_starts():
    """NVIDIA, 2026-12-28 20:58: 50 s after a restart omni was refused, because the calls under way were not counted yet."""
    from intello.quota import Gate
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"].update(max_concurrency=30, limits=[{"unit": "requests", "amount": 10, "mode": "rolling", "per": "minute"}])
    e = Env(env=ENV3, reg=reg)
    small = cand(e, "small")
    for _ in range(4):
        e.gate.started(small)
        e.gate.record(small, 10, "idle")
    e.t[0] += 5
    gate = Gate(e.reg, e.gate.db_path, clock=e.gate.clock, env=ENV3)
    e.t[0] += 5
    for _ in range(6):
        assert gate.check(small, 10, "interactive").allowed
        gate.started(small)
    assert not gate.check(small, 10, "interactive").allowed


def test_a_lone_bad_gateway_changes_nothing_but_two_in_a_row_make_a_pause():
    """omni on NVIDIA, 2026-12-28: 40 lone 502s in 3 days; all 167 calls under way at the time were answered, and so was every next one."""
    e = env3()
    small = cand(e, "small")
    state = lambda: e.gate.pacer.state(small.key)
    for _ in range(7):
        e.gate.record(small, 10, "idle")
        e.t[0] += 5
    e.t[0] = e.gate.failed(small, None, "429") + 1
    for _ in range(40):
        e.gate.succeeded(small)
    pace = state()["current_interval_s"]
    e.gate.failed(small, None, "HTTP 502")
    assert state()["state"] == "recovering" and state()["current_interval_s"] == pace      # no pause, no slow start
    e.gate.succeeded(small)
    for _ in range(2):
        e.gate.failed(small, None, "HTTP 502")
    assert state()["state"] == "cooling"


def test_a_text_task_leaves_the_daily_calls_of_a_vision_model_to_waiting_image_tasks():
    """Google, 2026-12-28: 325 of its first 800 calls of the day went to urgent summaries that NVIDIA could start at once,
    while 1,400 covers waited for the few models that see images."""
    img = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    day = [{"unit": "requests", "amount": 500, "per": "day", "mode": "fixed"}]

    def ran(limits=day, small_free=True, mode="idle", image=True, waited=0):
        reg = copy.deepcopy(REG3)
        reg["models"]["mid"]["features"] = [*reg["models"]["mid"]["features"], "vision"]
        reg["models"]["mid"]["limits"] = limits
        del reg["models"]["big"]
        e = Env(env=ENV3, reg=reg)
        if not small_free:
            e.gate.hold(cand(e, "small"), e.t[0] + 3600, "429")
        text = e.submit(kind="write", key="t", mode=mode, priority=60)[1]["task_id"]
        if image:
            e.submit(kind="cover", key="i", mode="idle", priority=30, input={"images": [img]})
        e.t[0] += waited
        with e.gate.one_pass():
            row = e.store.next_for(cand(e, "mid"))
        return "text" if row and row["task_id"] == text else row and "image"
    assert ran() == "image"
    assert ran(image=False) == "text"
    assert ran(small_free=False) == "text"                                  # no other model for it
    assert ran(limits=[{"unit": "requests", "amount": 30, "per": "minute", "mode": "rolling"}]) == "text"    # not scarce
    assert ran(mode="normal") == "text"
    assert ran(waited=200) == "text"


def test_free_slots_fill_without_waiting_for_the_next_tick(monkeypatch):
    """NVIDIA, 2026-12-28: 3 calls running, 15 slots for idle work and 18 summaries queued, but one start every 2.3 s."""
    import asyncio
    from intello import taskworker
    monkeypatch.setattr(taskworker, "TICK_S", 30)
    monkeypatch.setattr(taskworker, "PROBE_HOURS", 0)
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"]["max_concurrency"] = 4
    e = Env(env=ENV3, reg=reg)
    calls = []

    async def caller(c, messages, max_tokens, **kw):
        calls.append(c.model.name)
        await asyncio.sleep(60)
    e.worker.caller = caller
    for i in range(5):
        e.submit(kind="k", key=f"k{i}", mode="idle", models=["small"])

    async def go():
        loop = asyncio.create_task(e.worker.run_forever())
        await asyncio.sleep(2)
        loop.cancel()
        for t in list(e.worker._tasks):
            t.cancel()
    e.run(go())
    assert calls == ["small"] * 3                                           # three of the four slots are for idle work


def test_a_paced_model_starts_its_next_call_when_the_pace_allows_it_and_not_at_the_next_tick(monkeypatch):
    """NVIDIA, 2026-12-28: omni might start every 2.5 s, work was waiting, and it started every 3.7 s."""
    import asyncio
    from intello import taskworker
    monkeypatch.setattr(taskworker, "TICK_S", 30)
    monkeypatch.setattr(taskworker, "PROBE_HOURS", 0)
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"]["max_concurrency"] = 9
    e = Env(env=ENV3, reg=reg)
    with e.gate._db() as c:
        c.execute("INSERT INTO pacing (key, cap_interval, interval, last_call, last_change) VALUES ('a1/small', 1, 1, 0, ?)", (e.t[0],))
    calls = []

    async def caller(c, messages, max_tokens, **kw):
        if c.model.name == "small":                                         # not the canary of another model
            calls.append(e.t[0])
        await asyncio.sleep(60)
    e.worker.caller = caller
    for i in range(6):
        e.submit(kind="k", key=f"k{i}", mode="idle", models=["small"])

    async def go():
        loop = asyncio.create_task(e.worker.run_forever())
        began, t0 = asyncio.get_running_loop().time(), e.t[0]
        while (gone := asyncio.get_running_loop().time() - began) < 4:
            e.t[0] = t0 + gone
            await asyncio.sleep(0.01)
        loop.cancel()
        for t in list(e.worker._tasks):
            t.cancel()
    e.run(go())
    assert len(calls) >= 3 and all(b - a >= 0.99 for a, b in zip(calls, calls[1:]))
