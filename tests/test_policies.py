"""Provider/model/data filters (issue #4), groups + affinity + min_quality (issue #5), system/temperature."""
import asyncio
import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_tasks import Env, T0  # noqa: E402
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
    assert e.perf.quality("small", "structure") == {"score": 0.2, "samples": 6}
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
    assert a["by_model"]["small"]["calls"] == 240 and a["totals"]["calls"] < 1000   # 8000 tokens a minute, 2000 per call, 60 minutes
    assert a["cache_ttl_s"] == 45 and a["age_s"] == 0
    e.t[0] += 10
    b = c.get("/api/v1/capacity?within=3600&tokens_per_call=2000").json()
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
