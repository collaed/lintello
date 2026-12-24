"""Background task queue: registry, quota gate, matcher, worker, callbacks, feed, performance ledger."""
import asyncio
import hashlib
import hmac
import json
import os
import sys
import tempfile

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from intello import llmcall, perf as perfmod, quota, registry, taskworker, tasks  # noqa: E402

T0 = 1_800_000_000.0
REG = {
    "defaults": {"idle_pressure_threshold": 0.6, "interactive_reserve": 0.2},
    "providers": {"p": {"base_url": "http://p.invalid/v1"}},
    "accounts": {
        "a-lite": {"provider": "p", "key_env": ["K_LITE"], "limits": []},
        "a-big": {"provider": "p", "key_env": ["K_BIG"], "limits": []},
    },
    "models": {
        "tiny": {"provider": "p", "model": "tiny-1", "tier": "lite", "accounts": ["a-lite"], "context_window": 8000,
                 "features": ["text"], "limits": [{"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"}]},
        "big": {"provider": "p", "model": "big-1", "tier": "large", "accounts": ["a-big"], "context_window": 100000,
                "features": ["text", "vision"],
                "limits": [{"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"}]},
    },
}
ENV = {"K_LITE": "x", "K_BIG": "x"}
BODY = {"prompt": "Summarize.", "input": {"text": "hello"}, "needs": ["text"]}


class Env:
    def __init__(self, env=ENV, reg=REG, caller=None, transport=None, resolver=None):
        d = tempfile.mkdtemp()
        self.t = [T0]
        p = os.path.join(d, "reg.json")
        json.dump(reg, open(p, "w"))
        self.reg = registry.load(p)
        clock = lambda: self.t[0]
        self.gate = quota.Gate(self.reg, os.path.join(d, "q.db"), clock, env)
        self.store = tasks.TaskStore(self.reg, self.gate, os.path.join(d, "t.db"), clock, env,
                                     resolver=resolver or (lambda h, p, **k: [(2, 1, 6, "", ("93.184.216.34", p))]))
        self.perf = perfmod.Perf(self.reg, os.path.join(d, "p.db"), clock)
        self.store.perf = self.perf
        self.calls = []
        self.worker = taskworker.Worker(self.store, self.gate, self.reg, caller or self.ok_caller, transport, env,
                                        perf=self.perf, resolver=self.store._resolver)
        self.client = self.store.ensure_client("tester")

    async def ok_caller(self, cand, messages, max_tokens):
        self.calls.append(cand.model.name)
        return llmcall.CallResult("An answer.", 50, 10, {})

    def submit(self, **kw):
        return self.store.submit(self.client, {**BODY, **kw})

    def run(self, coro):
        return asyncio.run(coro)

    async def cycle(self):
        await self.worker.tick()
        await self.worker.drain()


# ---- registry / submit -------------------------------------------------
def test_vision_without_capable_model_is_422():
    e = Env(reg={**REG, "models": {"tiny": REG["models"]["tiny"]}})
    try:
        e.submit(needs=["text", "vision"])
        assert False, "expected 422"
    except tasks.TaskError as x:
        assert x.status == 422 and x.body["error"]["code"] == "no_capable_model"
        assert x.body["error"]["failed_constraint"] == "needs" and x.body["error"]["closest_model"] == "tiny"


def test_vision_task_only_reaches_vision_model():
    e = Env()
    e.submit(needs=["text", "vision"], key="v")
    e.run(e.cycle())
    assert e.calls == ["big"]


def test_idempotency_and_conflict():
    e = Env()
    s1, a = e.submit(key="k1")
    s2, b = e.submit(key="k1")
    assert (s1, s2) == (202, 200) and a["task_id"] == b["task_id"]
    try:
        e.submit(key="k1", prompt="different")
        assert False
    except tasks.TaskError as x:
        assert x.status == 409
    s3, c = e.submit(key="k1", prompt="different", replace=True)
    assert s3 == 202 and c["task_id"] != a["task_id"]


def test_inline_input_too_large_and_unsafe_callback():
    e = Env()
    try:
        e.submit(input={"text": "x" * (tasks.MAX_INPUT_CHARS + 1)})
        assert False
    except tasks.TaskError as x:
        assert x.status == 413
    e2 = Env(resolver=lambda h, p, **k: [(2, 1, 6, "", ("169.254.169.254", p))])
    try:
        e2.submit(callback={"url": "http://meta.example/hook"})
        assert False
    except tasks.TaskError as x:
        assert x.body["error"]["code"] == "callback_url_unsafe"


def test_lan_callback_allowed_by_default():
    e = Env(resolver=lambda h, p, **k: [(2, 1, 6, "", ("192.168.1.20", p))])
    assert e.submit(callback={"url": "http://nas.lan:8080/hook"})[0] == 202


# ---- matching ----------------------------------------------------------
def test_small_task_goes_to_lite_large_task_to_large():
    e = Env()
    _, small = e.submit(key="s")
    _, large = e.submit(key="l", min_tier="large")
    e.run(e.cycle())
    got = {t: e.store.get(e.client["client_id"], t)["model_used"] for t in (small["task_id"], large["task_id"])}
    assert got == {small["task_id"]: "tiny", large["task_id"]: "big"}


def test_large_slot_opening_first_takes_the_large_task():
    e = Env()
    e.submit(key="s")
    _, large = e.submit(key="l", min_tier="large")
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    assert e.store.next_for(big)["task_id"] == large["task_id"]


def test_context_never_exceeds_window():
    e = Env()
    _, t = e.submit(context_tokens=50000)
    e.run(e.cycle())
    assert e.calls == ["big"]


# ---- failure semantics -------------------------------------------------
def test_429_holds_only_that_model_and_costs_no_attempt():
    state = {"n": 0}

    async def caller(cand, messages, max_tokens):
        state["n"] += 1
        if cand.model.name == "tiny" and state["n"] == 1:
            raise llmcall.ProviderError("rate_limit", 429, "slow down", retry_after=120)
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    e.run(e.cycle())
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    assert abs(e.gate.held_until(tiny) - (T0 + 120)) < 1 and e.gate.held_until(big) is None
    row = e.store.row(t["task_id"])
    assert row["status"] == "queued" and row["attempts"] == 0
    e.run(e.cycle())   # the other model takes it while tiny is held
    assert e.store.get(e.client["client_id"], t["task_id"])["model_used"] == "big"


def test_5xx_counts_attempts_then_fails():
    async def caller(cand, messages, max_tokens):
        raise llmcall.ProviderError("server", 503, "down")
    e = Env(caller=caller)
    _, t = e.submit(max_attempts=2)
    for _ in range(6):
        e.run(e.cycle())
        e.t[0] += 4000
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "failed" and v["error"]["code"] == "provider_error" and v["attempts"] == 2


def test_context_overflow_rematches_to_larger_window_else_fails():
    async def caller(cand, messages, max_tokens):
        raise llmcall.ProviderError("context_overflow", 400, "too long")
    e = Env(caller=caller)
    _, t = e.submit(context_tokens=3000)
    for _ in range(4):
        e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "failed" and v["error"]["code"] == "context_overflow"
    assert v["attempts"] == 0 or v["error"]["retryable"] is False


def test_json_retry_then_success_and_schema():
    seq = iter(["not json", '```json\n{"summary": "s"}\n```'])

    async def caller(cand, messages, max_tokens):
        return llmcall.CallResult(next(seq), 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit(output={"format": "json", "schema": {"type": "object", "required": ["summary"]}})
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["result"] == {"json": {"summary": "s"}}


def test_restart_requeues_running_and_loses_nothing():
    e = Env()
    _, t = e.submit()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    assert e.store.claim(t["task_id"], tiny)
    assert e.store.row(t["task_id"])["status"] == "running"
    assert e.store.requeue_running() == 1
    r = e.store.row(t["task_id"])
    assert r["status"] == "queued" and r["attempts"] == 0
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "done"


def test_expired_task_fires_event():
    e = Env()
    _, t = e.submit(expires_at="2027-01-15T08:00:10Z", not_before="2027-01-16T00:00:00Z")
    e.t[0] = tasks.parse_ts("2027-01-15T08:00:20Z")
    assert e.store.expire_due() == 1
    assert e.store.get(e.client["client_id"], t["task_id"])["error"]["code"] == "expired"


# ---- callbacks ---------------------------------------------------------
def test_callback_retries_500_three_times_then_one_effective_delivery():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(500 if len(seen) <= 3 else 200)
    e = Env(transport=httpx.MockTransport(handler))
    _, t = e.submit(callback={"url": "http://nas.lan/hook"})
    e.run(e.cycle())
    for _ in range(6):
        e.run(e.worker.deliver_due())
        e.t[0] += 700
    assert len(seen) == 4
    ok = [r for r in seen if True][-1]
    body = ok.content
    ts = ok.headers["x-intello-timestamp"]
    secret = e.store.client_secret(e.client["client_id"])
    want = hmac.new(secret.encode(), ts.encode() + b"." + body, hashlib.sha256).hexdigest()
    assert ok.headers["x-intello-signature"] == f"sha256={want}"
    assert len({r.headers["x-intello-delivery"] for r in seen}) == 4          # unique per try
    assert {json.loads(r.content)["task_id"] for r in seen} == {t["task_id"]}  # de-duplicable
    assert json.loads(body)["event"] == "task.done" and json.loads(body)["attempt"] == 1


def test_callback_gives_up_after_schedule():
    e = Env(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    e.submit(callback={"url": "http://nas.lan/hook"})
    e.run(e.cycle())
    for _ in range(10):
        e.run(e.worker.deliver_due())
        e.t[0] += 30000
    with e.store._db() as c:
        assert c.execute("SELECT status FROM deliveries").fetchone()["status"] == "callback_failed"


# ---- pull feed ---------------------------------------------------------
def test_feed_returns_every_event_exactly_once_across_restarts():
    e = Env()
    for i in range(3):
        e.submit(key=f"k{i}")
    e.run(e.cycle())
    e.run(e.cycle())   # one call per account at a time: two tasks per pass
    cid, cursor, seen = e.client["client_id"], "0", []
    while True:
        out = e.store.events_since(cid, int(cursor), limit=2)   # small pages; "restart" = new call with stored cursor
        if not out["events"]:
            break
        seen += [(x["task_id"], x["event"]) for x in out["events"]]
        cursor = out["cursor"]
    assert len(seen) == len(set(seen)) == 9   # queued + running + done for 3 tasks
    assert e.store.events_since(cid, int(cursor))["events"] == []


# ---- quota gate --------------------------------------------------------
def test_interactive_keeps_reserve_when_queue_is_deep():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    for _ in range(95):
        if e.gate.check(tiny, 1, "normal").allowed:
            e.gate.record(tiny, 1, "normal")
    assert not e.gate.check(tiny, 1, "normal").allowed and not e.gate.check(tiny, 1, "idle").allowed
    assert e.gate.check(tiny, 1, "interactive").allowed
    used = e.gate.snapshot()[0]["rules"][0]["used"]
    assert used <= 80


def test_fixed_window_idle_threshold_falls_towards_reset():
    reg = json.loads(json.dumps(REG))
    reg["models"]["tiny"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "fixed",
                                        "reset": {"at": "00:00", "tz": "America/Los_Angeles"}}]
    e = Env(reg=reg)
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    e.t[0] = T0 - (T0 % 86400) + 8 * 3600 + 60     # 08:01 UTC = just after the PT reset
    for _ in range(45):
        e.gate.record(tiny, 1, "idle")
    assert not e.gate.check(tiny, 1, "idle").allowed          # 55 % free is below the early-window floor
    e.t[0] += 23 * 3600 + 1500                                # minutes before the next reset
    assert e.gate.check(tiny, 1, "idle").allowed              # lost-anyway budget may be spent


def test_interval_rule_one_per_n_seconds():
    reg = json.loads(json.dumps(REG))
    reg["models"]["tiny"]["limits"] = [{"unit": "requests", "amount": 1, "mode": "interval", "every_s": 1000}]
    e = Env(reg=reg)
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    assert e.gate.check(tiny, 1, "idle").allowed
    e.gate.record(tiny, 1, "idle")
    d = e.gate.check(tiny, 1, "interactive")
    assert not d.allowed and abs(d.wait_until - (T0 + 1000)) < 1
    e.t[0] += 1001
    assert e.gate.check(tiny, 1, "interactive").allowed


def test_headers_override_local_count_and_survive_restart():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    e.gate.observe(tiny, {"x-ratelimit-remaining-requests": "2", "x-ratelimit-reset-requests": "10m"})
    snap = lambda g: g.snapshot()[0]["rules"][0]
    assert snap(e.gate)["remaining"] == 2 and snap(e.gate)["source"] == "header"
    g2 = quota.Gate(e.reg, e.gate.db_path, lambda: e.t[0], ENV)       # new process, same file
    assert snap(g2)["remaining"] == 2
    e.t[0] += 700                                                     # reset passed: header no longer applies
    assert snap(e.gate)["source"] == "counted"


# ---- performance ledger ------------------------------------------------
def test_learned_ceiling_found_below_declared_window():
    e = Env()
    # 'big' declares 100k; 5 % bands = 5k. Healthy up to ~40k, failing from 45k.
    for tok in range(2000, 40000, 1500):
        for _ in range(3):
            e.perf.record("big", tok, "ok", 2.0, 100)
    for tok in range(45000, 80000, 2500):
        for _ in range(3):
            e.perf.record("big", tok, "invalid_output", 9.0, 100)
    c = e.perf.ceiling("big")
    assert c is not None and 35000 <= c <= 45000, c
    rep = e.perf.report("big")
    assert rep["effective_context"] == c < rep["declared_context_window"]


def test_overflow_is_a_hard_cap_and_ceiling_redirects_tasks():
    e = Env()
    e.perf.record("big", 79000, "overflow")
    assert e.perf.ceiling("big") == int(79000 * 0.95)
    _, t = e.submit(context_tokens=7000)            # fits tiny
    # a 90k task has only 'big' as capable model -> ceiling is soft, task still runs
    _, huge = e.submit(context_tokens=90000, key="huge")
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    assert e.store.static_ok(e.store.row(huge["task_id"]), big)
    # a 60k task also fits ... only big, so likewise allowed; but a task both can serve avoids big above ceiling
    reg = json.loads(json.dumps(REG))
    reg["models"]["tiny"]["context_window"] = 200000
    e2 = Env(reg=reg)
    e2.perf.record("big", 79000, "overflow")
    _, t2 = e2.submit(context_tokens=90000)
    assert not e2.store.static_ok(e2.store.row(t2["task_id"]), [c for c in e2.reg.candidates(ENV) if c.model.name == "big"][0])


def test_worker_records_runs_with_input_size():
    e = Env()
    e.submit()
    e.run(e.cycle())
    rows = e.perf._rows("tiny") + e.perf._rows("big")
    assert len(rows) == 1 and rows[0]["input_tokens"] == 50 and rows[0]["outcome"] == "ok"


# ---- HTTP layer --------------------------------------------------------
def test_http_roundtrip():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = Env()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    h = {"X-Intello-Client": "bookshelf"}
    r = c.post("/api/v1/tasks", json={**BODY, "key": "a"}, headers=h)
    assert r.status_code == 202, r.text
    tid = r.json()["task_id"]
    assert c.post("/api/v1/tasks", json={**BODY, "key": "a"}, headers=h).status_code == 200
    assert c.get(f"/api/v1/tasks/{tid}", headers=h).json()["status"] == "queued"
    assert c.get(f"/api/v1/tasks/{tid}", headers={"X-Intello-Client": "other"}).status_code == 404   # isolation
    assert "summary" in c.get(f"/api/v1/tasks/{tid}/explain", headers=h).json()
    assert c.post("/api/v1/tasks", json={"prompt": "x", "needs": ["telepathy"]}, headers=h).status_code == 422
    assert c.get("/api/v1/quota").json()["models"]
    ms = c.get("/api/v1/models?needs=vision&context_tokens=50000").json()["models"]
    assert {m["name"]: m["fits"] for m in ms} == {"tiny": False, "big": True}
    assert next(m for m in ms if m["name"] == "big")["effective_context"] == 100000
    assert c.get("/api/v1/models?available=true").json()["count"] == 2
    assert c.get("/api/v1/models/performance?model=big").json()["models"][0]["declared_context_window"] == 100000
    assert c.get("/api/v1/tasks/events?since=0", headers=h).json()["events"]
    assert c.patch(f"/api/v1/tasks/{tid}", json={"priority": 90}, headers=h).json()["priority"] == 90
    assert c.delete(f"/api/v1/tasks/{tid}", headers=h).json()["status"] == "cancelled"
    assert c.post("/api/v1/tasks/batch", json={"tasks": [BODY, {"nope": 1}]}, headers=h).json()["results"][1]["http_status"] == 422
    os.environ["INTELLO_TASK_AUTH"] = "key"
    try:
        assert c.post("/api/v1/tasks", json=BODY, headers=h).status_code == 401
        k = c.post("/api/v1/admin/clients", json={"name": "svc"}).json()["api_key"]
        assert c.post("/api/v1/tasks", json=BODY, headers={"Authorization": f"Bearer {k}"}).status_code == 202
    finally:
        del os.environ["INTELLO_TASK_AUTH"]


# ---- feedback from the first client (BrainyCat) --------------------------
def _fill_to_reserve(e, cand):
    for _ in range(95):
        if e.gate.check(cand, 1, "normal").allowed:
            e.gate.record(cand, 1, "normal")
    assert not e.gate.check(cand, 1, "normal").allowed


def test_idle_task_is_promoted_in_last_tenth_of_its_life():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    for c in (tiny, big):
        for _ in range(60):                    # 40 % free: below the 60 % idle threshold, above the 20 % reserve
            e.gate.record(c, 1, "idle")
    _, t = e.submit(expires_at="2027-01-15T12:00:00Z")      # queued at T0 = 2027-01-15T08:00:00Z, 4 h life
    row = e.store.row(t["task_id"])
    assert e.store.next_for(tiny) is None                    # idle: waits
    e.t[0] = tasks.parse_ts("2027-01-15T11:30:00Z")          # last 10 % starts 11:36
    assert e.store.next_for(tiny) is None
    e.t[0] = tasks.parse_ts("2027-01-15T11:40:00Z")
    assert e.store.next_for(tiny)["task_id"] == t["task_id"]  # promoted to normal


def test_normal_task_progresses_under_interactive_load_once_per_period():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    _fill_to_reserve(e, tiny)
    _fill_to_reserve(e, big)
    _, t1 = e.submit(mode="normal", key="n1")
    _, t2 = e.submit(mode="normal", key="n2")
    assert e.store.next_for(tiny) is None                      # reserve blocks it at first
    e.t[0] += tasks.STARVATION_S + 1
    first = e.store.next_for(tiny)
    assert first is not None                                   # guarantee: may dip into the reserve
    e.store.claim(first["task_id"], tiny)
    e.gate.record(tiny, 1, "interactive")
    assert e.store.next_for(tiny) is None                      # only once per period per model
    e.t[0] += tasks.STARVATION_S + 1
    assert e.store.next_for(tiny) is not None


def test_interactive_mode_task_uses_the_reserve_and_goes_first():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    _fill_to_reserve(e, tiny)
    _, low = e.submit(mode="normal", priority=99, key="a")
    _, hi = e.submit(mode="interactive", priority=1, key="b")
    assert e.store.next_for(tiny)["task_id"] == hi["task_id"]


def test_header_without_reset_expires_after_ttl():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    e.gate.observe(tiny, {"x-ratelimit-remaining-requests": "1"})   # no reset header
    rule = lambda: e.gate.snapshot()[0]["rules"][0]
    assert rule()["remaining"] == 1 and rule()["source"] == "header"
    e.t[0] += quota.HEADER_TTL_S + 1
    assert rule()["source"] == "counted" and rule()["remaining"] == 100


def test_legacy_sync_calls_feed_the_gate():
    from intello import gatebridge
    from intello.models import LLMProvider, Tier
    reg = json.loads(json.dumps(REG))
    reg["accounts"]["a-lite"]["limits"] = [{"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"}]
    e = Env(reg=reg)
    gatebridge.install(e.gate, e.reg)
    legacy = LLMProvider("Tiny", "some-other-model", "p", Tier.FREE, 8000, env_key="K_LITE")
    acct_rule = lambda: next(r for r in e.gate.snapshot()[0]["rules"] if r["scope"] == "account")
    assert acct_rule()["used"] == 0
    gatebridge.record_success(legacy, 30)                      # a call made through the old routes
    assert acct_rule()["used"] == 1                            # the queue now sees the spend
    gatebridge.observe_response(legacy, 429, {"retry-after": "90", "x-ratelimit-remaining-requests": "0"})
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    assert e.gate.held_until(tiny) is None                     # hold is on the legacy model name, not 'tiny'
    assert e.gate.held_until(type("C", (), {"account": tiny.account, "model": type("M", (), {"name": "some-other-model"})})()) is not None


def test_quality_per_model_and_kind():
    e = Env()
    for i in range(6):
        e.perf.record("tiny", 1000, "ok", 1.0, 50, f"t{i}", "summarize")
        e.perf.record("tiny", 1000, "ok", 1.0, 50, f"u{i}", "identify")
    for i in range(6):
        e.perf.feedback(f"u{i}", 0.2 if i < 4 else 0.9)       # identification checked by the client
    k = e.perf.report("tiny")["by_kind"]
    assert k["summarize"]["success_rate"] == 1.0 and k["summarize"]["avg_score"] is None
    assert k["identify"]["success_rate"] == round(2 / 6, 3) and k["identify"]["scored_runs"] == 6


def test_402_takes_the_account_out_of_rotation():
    async def caller(cand, messages, max_tokens):
        if cand.account.name == "a-lite":
            raise llmcall.classify(402, "payment required", {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    e.run(e.cycle())
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    assert e.gate.held_until(tiny) >= T0 + 3600          # the account, not just one model
    e.t[0] += 60                                          # past the task's 30 s back-off
    e.run(e.cycle())
    assert e.store.get(e.client["client_id"], t["task_id"])["model_used"] == "big"


def test_header_source_reported_even_when_equal_to_local_count():
    e = Env()
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    e.gate.observe(tiny, {"x-ratelimit-remaining-requests": "100", "x-ratelimit-reset-requests": "10m"})
    assert e.gate.snapshot()[0]["rules"][0]["source"] == "header"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
