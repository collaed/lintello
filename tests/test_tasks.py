"""Background task queue: registry, quota gate, matcher, worker, callbacks, feed, performance ledger."""
import asyncio
import copy
import hashlib
import hmac
import json
import os
import sys
import tempfile

import httpx
import pytest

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
        self._dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # removed with this Env
        d = self._dir.name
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


IMG = "data:image/png;base64,iVBORw0KGgo="


def test_an_image_reaches_a_vision_model_and_is_forgotten_afterwards():
    sent = []

    async def caller(cand, messages, max_tokens):
        sent.append((cand.model.name, messages[-1]["content"]))
        return llmcall.CallResult("Moby-Dick", 50, 10, {})
    e = Env(caller=caller)
    _, t = e.submit(input={"text": "Read it.", "images": [IMG]}, key="c")           # needs "vision" by itself
    assert e.store.images(t["task_id"]) == [IMG]
    e.run(e.cycle())
    name, content = sent[0]
    assert name == "big" and content[0]["type"] == "text" and "Read it." in content[0]["text"]
    assert content[1:] == [{"type": "image_url", "image_url": {"url": IMG}}]
    assert e.store.get(e.client["client_id"], t["task_id"])["status"] == "done" and e.store.images(t["task_id"]) == []


def test_another_image_is_another_task_and_a_replaced_or_cancelled_one_leaves_none():
    e = Env()
    _, a = e.submit(input={"images": [IMG]}, key="c")
    assert e.submit(input={"images": [IMG]}, key="c")[0] == 200
    other = IMG.replace("KGgo=", "KGgp=")
    with pytest.raises(tasks.TaskError) as x:
        e.submit(input={"images": [other]}, key="c")
    assert x.value.status == 409
    _, b = e.submit(input={"images": [other]}, key="c", replace=True)
    assert e.store.images(a["task_id"]) == [] and e.store.images(b["task_id"]) == [other]
    e.store.cancel(e.client["client_id"], b["task_id"])
    assert e.store.images(b["task_id"]) == []


@pytest.mark.parametrize("kw, status", [
    ({"input": {"images": ["https://example.org/a.png"]}}, 422), ({"input": {"images": IMG}}, 422),
    ({"input": {"images": [IMG + "\n"]}}, 422), ({"input": {"images": [IMG] * 5}}, 422),
    ({"input": {"images": [IMG[:-1] + "A" * tasks.MAX_IMAGE_CHARS]}}, 413),
    ({"input": {"images": [IMG]}, "judge": {"sample": 0.5}}, 422)])
def test_images_that_cannot_be_used_are_refused_at_submit(kw, status):
    with pytest.raises(tasks.TaskError) as x:
        Env().submit(**kw)
    assert x.value.status == status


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
        raise llmcall.ProviderError("server", 500, "down")
    e = Env(caller=caller)
    _, t = e.submit(max_attempts=2)
    for _ in range(6):
        e.run(e.cycle())
        e.t[0] += 4000
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "failed" and v["error"]["code"] == "provider_error" and v["attempts"] == 2


def test_a_retired_model_is_parked_and_the_task_moves_on_without_an_attempt():
    seen = []

    async def caller(cand, messages, max_tokens):
        seen.append(cand.model.name)
        if cand.model.name == "tiny":
            raise llmcall.classify(404, '{"error": "models/tiny-1 is no longer available to new users"}', {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 60
    v = e.store.get(e.client["client_id"], t["task_id"])
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    assert v["status"] == "done" and v["model_used"] == "big" and v["attempts"] == 1
    assert e.gate.held_until(tiny) > T0 + 80000 and seen.count("tiny") == 1


def test_a_retired_model_with_no_alternative_fails_cleanly():
    async def caller(cand, messages, max_tokens):
        raise llmcall.classify(404, "model does not exist", {})
    e = Env(caller=caller, reg={**REG, "models": {"big": REG["models"]["big"]}})
    _, t = e.submit()
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "failed" and v["error"]["code"] == "no_capable_model"


def test_a_zero_quota_429_parks_the_model_but_a_normal_429_does_not():
    body = "Quota exceeded for metric: generate_content_free_tier_requests, limit: 0, model: big-1"
    assert llmcall.classify(429, body, {}).kind == "no_quota"
    assert llmcall.classify(429, body, {"retry-after": "30"}).kind == "rate_limit"
    assert llmcall.classify(429, "slow down", {}).kind == "rate_limit"

    async def caller(cand, messages, max_tokens):
        if cand.model.name == "tiny":
            raise llmcall.classify(429, body, {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 60
    tiny = [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["model_used"] == "big" and e.gate.held_until(tiny) > T0 + 80000


def test_a_model_paused_for_our_account_is_a_wait_and_not_a_bad_key():
    """Token Harbor, 2026-12-29, after 90 calls in a few minutes."""
    e = llmcall.classify(403, '{"error":{"message":"\'x:free\' is paused for your account right now. This is automatic and affects only this one '
                         'model. Please try again later","type":"model_unavailable_for_account"}}', {})
    assert (e.kind, e.retry_after, e.account) == ("rate_limit", 3600, False)


REFUSED = '{"error":{"message":"Roleplaying (RP) requests are strictly not allowed","type":"policy_violation","code":"roleplay_not_allowed"}}'


def test_a_refused_text_goes_to_another_model_and_its_account_stays_in_use():
    """AetherComputee, 2026-12-29: 403 for a passage of a novel, and the whole account was parked as if the key were bad."""
    seen = []

    async def caller(cand, messages, max_tokens):
        seen.append(cand.model.name)
        if cand.model.name == "tiny":
            raise llmcall.classify(403, REFUSED, {})
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    for _ in range(2):
        e.run(e.cycle())
        e.t[0] += 60
    _, pinned = e.submit(models=["tiny"], key="pinned")
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 60
    tiny = next(c for c in e.reg.candidates(ENV) if c.model.name == "tiny")
    v, p = (e.store.get(e.client["client_id"], x["task_id"]) for x in (t, pinned))
    assert (v["status"], v["model_used"], v["attempts"]) == ("done", "big", 1)
    assert (p["status"], p["error"]["code"]) == ("failed", "content_refused")
    assert seen.count("tiny") == 2 and not e.gate.held_until(tiny)            # each text is sent there once, never again


def test_no_credit_parks_the_account_for_a_day_a_bad_key_for_an_hour():
    assert llmcall.auth_hold_seconds(llmcall.classify(402, "payment required", {})) == 86400
    assert llmcall.auth_hold_seconds(llmcall.classify(401, "bad key", {})) == 3600


def test_a_plain_404_on_the_request_is_still_an_attempt():
    assert llmcall.classify(404, "route not allowed", {}).kind == "client"


def test_a_server_error_moves_the_next_attempt_to_another_model():
    seen = []

    async def caller(cand, messages, max_tokens):
        seen.append(cand.model.name)
        if len(seen) == 1:
            raise llmcall.ProviderError("server", 500, "down")
        return llmcall.CallResult("ok", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 100
    assert len(seen) == 2 and seen[0] != seen[1]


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


def test_an_empty_answer_moves_the_next_attempt_to_another_model():
    seen = []

    async def caller(cand, messages, max_tokens):
        seen.append(cand.model.name)
        return llmcall.CallResult("" if cand.model.name == seen[0] else "A real answer.", 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit()
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 100
    v = e.store.get(e.client["client_id"], t["task_id"])
    # the first model is asked once more with room to reason, then another one takes over
    assert v["status"] == "done" and len(seen) == 3 and seen[0] == seen[1] != seen[2]


def test_an_answer_that_stays_invalid_moves_the_next_attempt_to_another_model():
    seen = []

    async def caller(cand, messages, max_tokens):
        seen.append(cand.model.name)
        return llmcall.CallResult("not json" if cand.model.name == seen[0] else '{"a": 1}', 5, 5, {})
    e = Env(caller=caller)
    _, t = e.submit(output={"format": "json"})
    for _ in range(3):
        e.run(e.cycle())
        e.t[0] += 100
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["attempts"] == 2 and seen[0] == seen[1] != seen[2]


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
    for _ in range(75):
        e.gate.record(tiny, 1, "idle")
    assert not e.gate.check(tiny, 1, "idle").allowed          # 25 % free is below the early-window floor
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


def test_good_answers_and_scores_do_not_make_every_ceiling_be_worked_out_again():
    e = Env()
    seen, real = [], e.perf._compute
    e.perf._compute = lambda m: seen.append(m) or real(m)
    look = lambda: [e.perf.ceiling(m) for m in ("small", "big")] and len(seen)
    assert look() == 2
    e.perf.record("small", 100, "ok", 1, 50, "tsk_1", "write")
    e.perf.feedback("tsk_1", 0.9)
    assert look() == 2
    e.perf.feedback("tsk_1", 0.2)                                       # a bad score counts at once, for its own model
    assert look() == 3 and seen[-1] == "small"
    e.perf.record("big", 100, "overflow", None, 0, "tsk_2", "write")
    assert look() == 4 and seen[-1] == "big"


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


def test_interactive_avoids_a_much_slower_model_but_idle_keeps_tier_order():
    e = Env()
    for _ in range(6):
        e.perf.record("tiny", 100, "ok", 20.0, 10)     # lite model is currently slow
        e.perf.record("big", 100, "ok", 1.0, 10)       # large one is fast
    assert e.perf.latency("tiny")["p50_s"] == 20.0
    _, idle = e.submit(mode="idle", key="i")
    _, hot = e.submit(mode="interactive", key="h")
    tiny = _tiny(e)
    big = [c for c in e.reg.candidates(ENV) if c.model.name == "big"][0]
    row_h = e.store.row(hot["task_id"])
    assert e.store._outpaced(row_h, tiny, e.t[0]) is True        # interactive steps aside
    assert e.store._outpaced(row_h, big, e.t[0]) is False        # the fast model keeps it
    assert e.store._outpaced(e.store.row(idle["task_id"]), tiny, e.t[0]) is False   # idle ordering unchanged
    e.run(e.cycle())                                              # end to end: hot -> big, idle -> tiny
    assert sorted(e.calls) == ["big", "tiny"]
    assert e.store.row(hot["task_id"])["model_used"].startswith("big") and e.store.row(idle["task_id"])["model_used"].startswith("tiny")


def test_no_latency_data_means_no_skipping():
    e = Env()
    e.perf.record("tiny", 100, "ok", 20.0, 10)                    # fewer than LAT_MIN_RUNS samples
    _, hot = e.submit(mode="interactive")
    assert e.perf.latency("tiny") is None
    assert e.store._outpaced(e.store.row(hot["task_id"]), _tiny(e), e.t[0]) is False


def test_worker_records_runs_with_input_size():
    e = Env()
    e.submit()
    e.run(e.cycle())
    rows = e.perf._rows("tiny") + e.perf._rows("big")
    assert len(rows) == 1 and rows[0]["input_tokens"] == 50 and rows[0]["outcome"] == "ok"


# ---- HTTP layer --------------------------------------------------------
def test_overview_shows_use_state_and_projects_without_any_content():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = Env()
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    e.submit(prompt="a very private question")
    e.run(e.cycle())
    e.submit(needs=["vision"], not_before="2030-01-01T00:00:00Z")
    e.gate.hold(next(x for x in e.reg.candidates(ENV) if x.model.name == "big"), T0 + 7200, "auth", scope="account")
    d = c.get("/api/v1/overview").json()
    a = {x["account"]: x for x in d["accounts"]}
    assert a["a-lite"]["calls"] == 1 and a["a-lite"]["hours"][-1] == 1 and a["a-lite"]["ready"] == 1
    assert a["a-lite"]["allowance"] == {"unit": "requests", "used": 1, "limit": 100, "per_s": 86400, "resets_at": None, "rate": None}
    assert a["a-big"]["key_refused"] and a["a-big"]["ready"] == 0
    assert [(x["client"], x["done"], x["queued"]) for x in d["clients"]] == [("tester", 1, 1)]
    m = {x["model"]: x for x in d["models"]}
    assert (m["tiny"]["calls"], m["tiny"]["answered"], m["tiny"]["on"][0]["state"]) == (1, 1, "ready")
    assert m["big"]["on"] == [{"account": "a-big", "state": "held", "reason": "auth", "until": T0 + 7200}]
    text = json.dumps(d)
    assert "private" not in text and "An answer" not in text and e.store.client_secret("cl_tester") not in text
    e.t[0] += 10
    assert c.get("/api/v1/overview").json()["at"] == T0           # one reading for every page that is open
    c.delete("/api/v1/admin/holds/a-big")
    assert not {x["account"]: x for x in c.get("/api/v1/overview").json()["accounts"]}["a-big"]["key_refused"]


def test_overview_counts_a_limit_per_minute_as_what_it_allows_in_a_day():
    from intello import overview
    reg = copy.deepcopy(REG)
    reg["accounts"]["a-lite"]["limits"] = [{"unit": "requests", "amount": 2, "per": "minute", "mode": "rolling"}]
    reg["models"]["tiny"]["limits"] = []
    e = Env(reg=reg)
    e.submit()
    e.run(e.cycle())
    a = {x["account"]: x for x in overview.build(e.store, e.gate, e.perf, e.worker, T0 + 1)["accounts"]}["a-lite"]["allowance"]
    assert (a["used"], a["limit"], a["rate"]) == (1, 2880, {"amount": 2, "per_s": 60})


def test_overview_puts_the_free_providers_we_want_first_and_those_we_tried_last(monkeypatch):
    from types import SimpleNamespace
    from intello import overview
    monkeypatch.setattr(overview, "LEADS", {"wanted": {"Zeta": "Many calls.", "Beta": "Large models."}, "tried": {"Alpha": "Closed."}})
    row = {"url": "https://x.example", "api": None, "limits": "", "models": "", "no_key": False}
    lists = {"public_list": {n: row for n in ("Alpha", "Beta", "Gamma", "New one", "zeta")}, "tested_list": {}}
    st = {**lists, "history": [{"public_list": {"new": ["New one"]}}]}
    got = overview._unused(SimpleNamespace(st=st), {})
    assert [(x["name"], x["verdict"], x["why"]) for x in got] == [
        ("zeta", "wanted", "Many calls."), ("Beta", "wanted", "Large models."), ("New one", None, None), ("Gamma", None, None),
        ("Alpha", "tried", "Closed.")]


def test_overview_asks_for_the_daily_claim_until_a_person_says_it_is_done():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    reg = copy.deepcopy(REG)
    reg["accounts"]["a-lite"].update(claim={"url": "https://x.example", "what": "5M tokens"}, limits=[
        {"unit": "tokens", "amount": 1000000, "per": "day", "mode": "fixed", "reset": {"at": "18:30", "tz": "UTC"}}])
    e = Env(reg=reg)
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    claims = lambda: {x["account"]: x["claim"] for x in c.get("/api/v1/overview").json()["accounts"]}
    due = claims()["a-lite"]
    assert (due["url"], due["what"], due["due"], claims()["a-big"]) == ("https://x.example", "5M tokens", True, None)
    e.gate.hold(next(x for x in e.reg.candidates(ENV) if x.model.name == "tiny"), T0 + 7200, "429")
    assert c.post("/api/v1/admin/claims/a-lite").status_code == 200
    d = {x["account"]: x for x in c.get("/api/v1/overview").json()["accounts"]}["a-lite"]
    assert not d["claim"]["due"] and d["ready"] == 1            # what was refused for want of the claim is asked again
    e.t[0] = due["since"] + 86400 - 1
    c.post("/api/v1/admin/claims/a-lite")
    assert not claims()["a-lite"]["due"]
    e.t[0] += 2                                                 # the provider's midnight
    c.delete("/api/v1/admin/holds/a-big")                       # a fresh reading
    assert claims()["a-lite"]["due"]
    assert c.post("/api/v1/admin/claims/a-big").status_code == 404


def test_overview_does_not_add_a_models_part_to_the_allowance_of_its_account():
    from intello import overview
    reg = copy.deepcopy(REG)
    reg["accounts"]["a-lite"]["limits"] = [{"unit": "requests", "amount": 50, "per": "day", "mode": "rolling"}]
    reg["models"]["tiny"]["limits"] = [{"unit": "requests", "amount": 10, "per": "day", "mode": "rolling"}]
    e = Env(reg=reg)
    e.submit()
    e.run(e.cycle())
    a = {x["account"]: x for x in overview.build(e.store, e.gate, e.perf, e.worker, T0 + 1)["accounts"]}["a-lite"]["allowance"]
    assert (a["used"], a["limit"]) == (1, 50)


def test_overview_leaves_out_models_that_are_not_free_for_our_key():
    from intello import overview
    reg = copy.deepcopy(REG)
    reg["models"]["big"]["accounts"] = ["a-lite"]
    e = Env(reg=reg)
    e.gate.hold(next(x for x in e.reg.candidates(ENV) if x.model.name == "big"), T0 + 7200, "no_quota")
    a = {x["account"]: x for x in overview.build(e.store, e.gate, e.perf, e.worker, T0)["accounts"]}["a-lite"]
    assert (a["models"], a["ready"], a["allowance"]["limit"], a["key_refused"]) == (1, 1, 100, False)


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
    evs = c.get("/api/v1/tasks/events?since=0", headers=h).json()
    assert evs["events"]
    now = c.get("/api/v1/tasks/events?since=latest", headers=h).json()   # a new reader need not replay the history
    assert now == {"events": [], "cursor": evs["cursor"]}
    assert c.patch(f"/api/v1/tasks/{tid}", json={"priority": 90}, headers=h).json()["priority"] == 90
    assert c.delete(f"/api/v1/tasks/{tid}", headers=h).json()["status"] == "cancelled"
    assert c.post("/api/v1/tasks/batch", json={"tasks": [BODY, {"nope": 1}]}, headers=h).json()["results"][1]["http_status"] == 422
    outside = {**h, "X-Intello-Inline-Only": "1"}        # set by the bridge for a client outside the LAN
    for extra in ({"input": {"ref": "http://192.168.3.1/"}}, {"callback": {"url": "http://192.168.3.1/"}}, {"upstream": "x"}):
        r = c.post("/api/v1/tasks", json={**BODY, **extra}, headers=outside)
        assert (r.status_code, r.json()["error"]["code"]) == (403, "inline_only"), r.text
    assert c.post("/api/v1/tasks", json=BODY, headers=outside).status_code == 202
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
        for _ in range(75):                    # 25 % free: below the 30 % idle threshold, above the 20 % reserve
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


def test_headers_that_count_something_else_are_ignored_where_the_account_says_so():
    """Malibu's x-ratelimit-remaining-requests is about simultaneous calls: 0 left there does not end the day."""
    for ignore, remaining in ((False, 0), (True, 99)):
        reg = copy.deepcopy(REG)
        reg["accounts"]["a-lite"]["ignore_headers"] = ignore
        e = Env(reg=reg)
        tiny = next(c for c in e.reg.candidates(ENV) if c.model.name == "tiny")
        e.gate.record(tiny, 1, "normal", {"x-ratelimit-remaining-requests": "0"})
        snap = next(s for s in e.gate.snapshot() if s["model"] == "tiny")
        assert snap["rules"][0]["remaining"] == remaining, ignore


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
    assert e.gate.held_until(type("C", (), {"account": tiny.account, "model": type("M", (), {"name": "some-other-model"}), "quota_model": "some-other-model"})()) is not None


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


# ---- upstream APIs behind the same gate -----------------------------------
UP_REG = json.loads(json.dumps(REG))
UP_REG["upstreams"] = {"books": {
    "base_url": "https://books.example", "path_prefix": "/v1/", "auth": {"in": "query", "name": "key", "env": ["BOOKS_KEY"]},
    "limits": [{"unit": "requests", "amount": 10, "per": "day", "mode": "fixed", "reset": {"at": "00:00", "tz": "UTC"}}]}}


def _http_env(handler):
    calls = []

    async def http(method, url, params, body, headers):
        calls.append((method, url, dict(params), body))
        return handler(len(calls))
    e = Env(reg=UP_REG, env={**ENV, "BOOKS_KEY": "sekret"})
    e.worker.http = http
    e.calls_http = calls
    return e


def test_upstream_task_is_throttled_by_the_gate_and_returns_data():
    e = _http_env(lambda n: (200, {}, '{"totalItems": 3}'))
    s, t = e.store.submit(e.client, {"upstream": "books", "key": "isbn-1",
                                      "request": {"path": "/v1/volumes", "query": {"q": "isbn:123"}}})
    assert s == 202
    e.run(e.cycle())
    v = e.store.get(e.client["client_id"], t["task_id"])
    assert v["status"] == "done" and v["result"] == {"http": {"status": 200, "json": {"totalItems": 3}}}
    assert e.calls_http[0][1] == "https://books.example/v1/volumes" and e.calls_http[0][2]["key"] == "sekret"
    assert "sekret" not in json.dumps(v)                            # the key never reaches the client
    assert e.calls == []                                            # no LLM was involved
    snap = next(m for m in e.gate.snapshot() if m["account"] == "up:books")
    assert snap["rules"][0]["used"] == 1


def test_upstream_429_and_quota_403_hold_without_costing_an_attempt():
    e = _http_env(lambda n: (429, {"retry-after": "120"}, "slow") if n == 1 else (200, {}, "{}"))
    _, t = e.store.submit(e.client, {"upstream": "books", "request": {"path": "/v1/volumes"}})
    e.run(e.cycle())
    row = e.store.row(t["task_id"])
    assert row["status"] == "queued" and row["attempts"] == 0
    cand = [c for c in e.reg.candidates(e.worker.env) if c.account.name == "up:books"][0]
    assert abs(e.gate.held_until(cand) - (T0 + 120)) < 1
    e.t[0] += 130
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["status"] == "done"
    e2 = _http_env(lambda n: (403, {}, '{"error": {"errors": [{"reason": "dailyLimitExceeded"}], "message": "Quota exceeded"}}'))
    _, t2 = e2.store.submit(e2.client, {"upstream": "books", "request": {"path": "/v1/volumes"}})
    e2.run(e2.cycle())
    assert e2.store.row(t2["task_id"])["status"] == "queued" and e2.store.row(t2["task_id"])["attempts"] == 0


def test_upstream_404_is_an_answer_5xx_is_an_attempt():
    e = _http_env(lambda n: (404, {}, '{"error": "no such volume"}'))
    _, t = e.store.submit(e.client, {"upstream": "books", "request": {"path": "/v1/volumes/x"}})
    e.run(e.cycle())
    assert e.store.get(e.client["client_id"], t["task_id"])["result"]["http"]["status"] == 404
    e5 = _http_env(lambda n: (503, {}, "down"))
    _, t5 = e5.store.submit(e5.client, {"upstream": "books", "request": {"path": "/v1/volumes"}, "max_attempts": 1})
    e5.run(e5.cycle())
    assert e5.store.get(e5.client["client_id"], t5["task_id"])["status"] == "failed"


def test_upstream_request_validation_blocks_escapes():
    e = _http_env(lambda n: (200, {}, "{}"))
    bad = ["/other/x", "/v1/../admin", "//evil.example/v1/x", "/v1/x?key=1", "/v1/@evil", "/v1/x#f"]
    for path in bad:
        try:
            e.store.submit(e.client, {"upstream": "books", "request": {"path": path}})
            assert False, path
        except tasks.TaskError as x:
            assert x.status == 422, path
    try:
        e.store.submit(e.client, {"upstream": "nope", "request": {"path": "/v1/x"}})
        assert False
    except tasks.TaskError as x:
        assert x.body["error"]["code"] == "unknown_upstream"


def test_upstream_calls_are_spread_by_the_idle_threshold():
    e = _http_env(lambda n: (200, {}, "{}"))
    for i in range(10):
        e.store.submit(e.client, {"upstream": "books", "key": f"k{i}", "request": {"path": "/v1/volumes"}})
    for _ in range(12):
        e.run(e.cycle())
    done = sum(1 for t in e.store.list(e.client["client_id"]) if t["status"] == "done")
    assert 0 < done < 10      # idle work stops at the fill threshold instead of draining the daily budget


def test_validate_is_a_dry_run_with_a_matching_preview():
    e = Env()
    out = e.store.validate(e.client, {**BODY, "needs": ["vision"], "min_tier": "medium"})
    assert out["valid"] and out["capable_models"] == ["big"] and out["normalised"]["context_tokens"] > 0
    assert out["normalised"]["needs"] == ["text", "vision"]
    assert e.store.list(e.client["client_id"]) == []                       # nothing was stored
    try:
        e.store.validate(e.client, {**BODY, "needs": ["telepathy"]})
        assert False
    except tasks.TaskError as x:
        assert x.body["error"]["code"] == "no_capable_model"


def test_test_callback_sends_a_verifiable_signature():
    seen = []
    e = Env(transport=httpx.MockTransport(lambda r: (seen.append(r), httpx.Response(204))[1]),
            resolver=lambda h, p, **k: [(2, 1, 6, "", ("192.168.3.5", p))])
    out = e.run(e.worker.test_delivery(e.client, "http://brainycat.lan:9000/hook"))
    assert out["delivered"] and out["http_status"] == 204
    r = seen[0]
    secret = e.store.client_secret(e.client["client_id"])
    want = hmac.new(secret.encode(), r.headers["x-intello-timestamp"].encode() + b"." + r.content, hashlib.sha256).hexdigest()
    assert r.headers["x-intello-signature"] == f"sha256={want}" and r.headers["x-intello-event"] == "task.test"
    assert e.store.list(e.client["client_id"]) == []


def test_keyless_upstream_with_key_required_is_rejected_clearly():
    reg = json.loads(json.dumps(UP_REG))
    reg["upstreams"]["books"]["key_required"] = True
    e = Env(reg=reg)                                   # no BOOKS_KEY in env
    try:
        e.store.submit(e.client, {"upstream": "books", "request": {"path": "/v1/volumes"}})
        assert False
    except tasks.TaskError as x:
        assert x.body["error"]["code"] == "no_capable_model"


# ---- adaptive back-off and cooldown ---------------------------------------
from intello import pacer as pc  # noqa: E402


def _tiny(e):
    return [c for c in e.reg.candidates(ENV) if c.model.name == "tiny"][0]


def _calls_every(e, cand, n, spacing):
    """n calls of ours, `spacing` seconds apart, ending now."""
    e.t[0] -= spacing * (n - 1)
    for _ in range(n):
        e.gate.record(cand, 1, "idle")
        e.t[0] += spacing
    e.t[0] -= spacing


def test_failure_cools_down_then_restarts_at_half_speed_below_the_failing_rate():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 7, 5.0)                       # we were calling every 5 s (12 per minute) when it failed
    until = e.gate.failed(tiny, None, "429")
    assert 30 <= until - e.t[0] <= 33                    # first cooldown: 30 s plus up to 10 % jitter
    d = e.gate.check(tiny, 1, "interactive")
    assert not d.allowed and "cooling down" in d.reasons[0]   # cooldown blocks every mode
    e.t[0] = until + 0.1
    st = e.gate.pacer.state(tiny.key, e.t[0])
    assert st["state"] == "recovering"
    assert abs(st["failed_at_interval_s"] - 5.0) < 0.01
    assert abs(st["safe_interval_s"] - 5.0 / pc.BETA) < 0.01          # ceiling: 85 % of the failing rate
    assert abs(st["current_interval_s"] - 2 * 5.0 / pc.BETA) < 0.01   # slow start: half the safe rate


def test_ramp_is_gentle_and_never_passes_the_safe_ceiling():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 7, 5.0)
    e.t[0] = e.gate.failed(tiny, None, "429") + 0.1
    safe = 5.0 / pc.BETA
    seen = []
    for _ in range(600):
        if not e.gate.check(tiny, 1, "idle").allowed:
            e.t[0] += 1.0
            continue
        e.gate.record(tiny, 1, "idle")
        e.gate.succeeded(tiny)
        seen.append(e.gate.pacer.state(tiny.key, e.t[0])["current_interval_s"])
    assert seen == sorted(seen, reverse=True)                              # only ever speeds up
    assert all(b / a >= pc.STEP - 0.005 for a, b in zip(seen, seen[1:]))   # by small steps
    assert min(seen) >= round(safe, 2)                                     # never faster than the ceiling
    assert abs(seen[-1] - safe) < 0.02                                     # and it does get there


def test_failing_again_slows_the_ceiling_and_doubles_the_cooldown():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 7, 5.0)
    u1 = e.gate.failed(tiny, None, "429")
    cap1 = e.gate.pacer.state(tiny.key, u1 + 1)["safe_interval_s"]
    e.t[0] = u1 + 0.1
    for _ in range(40):                                  # ramp all the way to the ceiling
        if e.gate.check(tiny, 1, "idle").allowed:
            e.gate.started(tiny); e.gate.record(tiny, 1, "idle"); e.gate.succeeded(tiny)
        e.t[0] += 1.0
    u2 = e.gate.failed(tiny, None, "429")                # even the ceiling was too much
    st = e.gate.pacer.state(tiny.key, u2 + 1)
    assert st["safe_interval_s"] > cap1 * 1.1            # a new, slower ceiling
    assert 60 <= u2 - e.t[0] <= 66                       # cooldown doubled: 60 s


def test_a_failure_with_no_evidence_of_a_too_fast_pace_only_cools_down():
    e = Env()
    tiny = _tiny(e)
    e.gate.record(tiny, 1, "idle")                       # one lone call, then the service falls over
    until = e.gate.failed(tiny, None, "503")
    e.t[0] = until + 0.1
    st = e.gate.pacer.state(tiny.key, e.t[0])
    assert st["safe_interval_s"] is None                 # no invented speed limit
    assert e.gate.check(tiny, 1, "idle").allowed         # first call after the cooldown is the probe


def test_a_retry_after_that_proves_wrong_gives_way_to_our_own_backoff():
    from intello import pacer
    with tempfile.TemporaryDirectory() as d:
        t = [T0]
        p = pacer.Pacer(os.path.join(d, "p.db"), lambda: t[0], rng=lambda: 0.0)
        waits = []
        for _ in range(12):
            until = p.failure("a/m", [], retry_after=1)
            waits.append(until - t[0])
            t[0] = until + 0.1
        assert waits[:5] == [1, 30, 60, 120, 240] and waits[-1] == 3600
        p.success("a/m", t[0])
        assert p.failure("a/m", [], retry_after=1) - t[0] == 1            # it answered again: its word counts again
        with p._db() as c:
            c.execute("UPDATE pacing SET fails=5000, in_a_row=5000")
        assert p.failure("a/m", [], retry_after=None) - t[0] == 3600       # no overflow


def test_a_refusal_far_below_the_declared_rate_sets_no_speed_limit():
    """Somebody else uses the same key: we made 3 of the 10 calls a minute that are allowed."""
    reg = copy.deepcopy(REG)
    reg["models"]["tiny"]["limits"].append({"unit": "requests", "amount": 10, "per": "minute", "mode": "rolling"})
    for n, limited in ((3, False), (9, True)):
        e = Env(reg=reg)
        tiny = _tiny(e)
        _calls_every(e, tiny, n, 5.0)
        e.gate.refused(tiny, llmcall.ProviderError("rate_limit", 429, "slow down", retry_after=20.0))
        until = e.t[0] + 20
        assert e.gate.pacer.state(tiny.key)["cooldown_until"] == until
        assert (e.gate.pacer.state(tiny.key, until + 1)["safe_interval_s"] is not None) == limited
    e = Env(reg=reg)                                      # no word from the provider: our pace is the best guess, as before
    _calls_every(e, _tiny(e), 3, 5.0)
    e.gate.refused(_tiny(e), llmcall.ProviderError("rate_limit", 429, "slow down"))
    assert e.gate.pacer.state(_tiny(e).key)["safe_interval_s"]


def test_retry_after_is_honoured_exactly():
    e = Env()
    tiny = _tiny(e)
    until = e.gate.failed(tiny, 120.0, "429")
    assert until == e.t[0] + 120


def test_sustained_clean_running_relaxes_the_ceiling_and_finally_forgets():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 7, 5.0)
    e.t[0] = e.gate.failed(tiny, None, "429") + 0.1
    for _ in range(600):
        if e.gate.check(tiny, 1, "idle").allowed:
            e.gate.started(tiny); e.gate.record(tiny, 1, "idle"); e.gate.succeeded(tiny)
        e.t[0] += 1.0
    caps = []
    for _ in range(6):
        e.t[0] += pc.RELAX_S + 1
        e.gate.check(tiny, 1, "idle")                    # relaxation happens as pacing is consulted
        caps.append(e.gate.pacer.state(tiny.key, e.t[0]).get("safe_interval_s"))
    assert caps[0] and caps[0] < 5.0 / pc.BETA           # the ceiling creeps up (spacing shrinks)
    assert caps[-1] is None                              # eventually the trouble is forgotten
    assert e.gate.pacer.state(tiny.key, e.t[0]) == {"state": "normal"}


def test_interactive_ignores_recovery_spacing_but_not_cooldown():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 7, 5.0)
    e.t[0] = e.gate.failed(tiny, None, "429") + 0.1
    e.gate.started(tiny); e.gate.record(tiny, 1, "idle"); e.gate.succeeded(tiny)
    assert not e.gate.check(tiny, 1, "idle").allowed          # inside the recovery spacing
    assert e.gate.check(tiny, 1, "interactive").allowed       # an interactive call may test the water


def test_pacing_state_survives_a_restart_and_is_reported_by_quota():
    e = Env()
    tiny = _tiny(e)
    _calls_every(e, tiny, 5, 4.0)
    until = e.gate.failed(tiny, None, "503")
    g2 = quota.Gate(e.reg, e.gate.db_path, lambda: e.t[0], ENV)
    assert not g2.check(tiny, 1, "idle").allowed
    snap = next(m for m in g2.snapshot() if m["model"] == "tiny")
    assert snap["pacing"]["state"] == "cooling" and snap["pacing"]["cooldown_until"] == until


def test_worker_5xx_triggers_cooldown_and_success_eases_it():
    seq = iter([llmcall.ProviderError("server", 500, "down"), llmcall.CallResult("ok", 5, 5, {}),
                llmcall.CallResult("ok", 5, 5, {})])

    async def caller(cand, messages, max_tokens):
        r = next(seq)
        if isinstance(r, Exception):
            raise r
        return r
    reg = json.loads(json.dumps(REG))
    del reg["models"]["big"]
    e = Env(reg=reg, caller=caller)
    e.submit(max_attempts=5)
    e.run(e.cycle())
    tiny = _tiny(e)
    assert e.gate.pacer.state(tiny.key, e.t[0])["state"] == "cooling"
    e.t[0] += 400                                         # past cooldown and the task's own back-off
    e.run(e.cycle())
    st = e.gate.pacer.state(tiny.key, e.t[0])
    assert e.store.list(e.client["client_id"])[0]["status"] == "done" and st["failures"] == 1


def test_probe_runs_once_per_account_survives_restart_and_cannot_block_matching():
    import intello.taskworker as tw
    calls = []

    async def caller(cand, messages, max_tokens):
        calls.append(cand.account.name)
        return llmcall.CallResult("ok", 1, 1, {})
    e = Env(caller=caller)
    old = tw.PROBE_HOURS
    tw.PROBE_HOURS = 6
    try:
        e.run(e.worker.probe())
        assert sorted(calls) == ["a-big", "a-lite"]                       # one call per account
        w2 = taskworker.Worker(e.store, e.gate, e.reg, caller, env=ENV)    # "restart": new worker, same database
        e.run(w2.probe())
        assert len(calls) == 2                                            # not re-probed
        e.t[0] += 7 * 3600
        e.run(w2.probe())
        assert len(calls) == 4                                            # due again after PROBE_HOURS
    finally:
        tw.PROBE_HOURS = old

    async def hang(cand, messages, max_tokens):
        await asyncio.sleep(60)
    e2 = Env(caller=hang)
    tw.PROBE_TIMEOUT_S, saved = 0.05, tw.PROBE_TIMEOUT_S
    tw.PROBE_HOURS = 6
    try:
        e2.run(e2.worker.probe())                                         # returns promptly instead of hanging
    finally:
        tw.PROBE_TIMEOUT_S, tw.PROBE_HOURS = saved, old


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
