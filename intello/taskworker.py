"""Task worker: matches free slots to queued tasks, runs them, delivers callbacks.

Failure semantics (feature request section 7):
  429 / retry-after        hold that model until the stated time; task re-queued, NOT an attempt
  5xx / network / 4xx      an attempt; exponential back-off per task
  context overflow         exclude that model and re-match to a larger window; none left -> failed
  invalid json / schema    one immediate retry with a stricter instruction, then an attempt
  restart                  running tasks go back to queued (TaskStore.requeue_running)
"""
import asyncio
import hashlib
import hmac
import json
import os
import re
import time

import httpx
import jsonschema

from . import llmcall, netsafe
from .log import log
from .registry import TIERS
from .tasks import BACKOFF_S

TICK_S = float(os.environ.get("INTELLO_TASK_TICK", "2"))
PROBE_HOURS = float(os.environ.get("INTELLO_PROBE_HOURS", "6"))
CALLBACK_TIMEOUT_S = 10
INPUT_FETCH_MAX = 5_000_000

SYSTEM = ("You are completing a background task for another application. Follow the instruction exactly "
          "and output only the requested result, with no preamble.")


def build_messages(prompt: str, input_text: str | None, output: dict, strict: bool = False) -> list:
    user = prompt if not input_text else f"{prompt}\n\n---\n{input_text}"
    if output["format"] == "json":
        user += "\n\nReturn ONLY a single valid JSON value. No markdown fences, no commentary."
        if output.get("schema"):
            user += f"\nIt must validate against this JSON Schema:\n{json.dumps(output['schema'])}"
        if strict:
            user += "\nYour previous answer was not valid. Output raw JSON only, starting with { or [."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_output(text: str, output: dict):
    """(ok, result dict or error message)."""
    if output["format"] == "text":
        return (True, {"text": text}) if text.strip() else (False, "empty answer")
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    t = m.group(1) if m else t
    try:
        val = json.loads(t)
    except ValueError as e:
        return False, f"not valid JSON: {e}"
    if output.get("schema"):
        try:
            jsonschema.validate(val, output["schema"])
        except jsonschema.ValidationError as e:
            return False, f"schema mismatch: {e.message}"
    return True, {"json": val}


class Worker:
    def __init__(self, store, gate, registry, caller=None, transport=None, env=os.environ, fetch=None, perf=None,
                 resolver=None):
        self.store, self.gate, self.reg, self.env = store, gate, registry, env
        self.perf = perf
        self._resolve = {"resolve": resolver} if resolver else {}
        self.caller = caller or self._default_caller
        self.transport = transport      # httpx transport for callbacks (tests)
        self.fetch = fetch or self._default_fetch
        self.busy: dict[str, int] = {}
        self._tasks: set = set()
        self._last_waste: dict[str, float] = {}
        self._last_probe: dict[str, float] = {}
        self._stop = False

    # ---- provider call -------------------------------------------------
    async def _default_caller(self, cand, messages, max_tokens):
        return await llmcall.chat(self.reg.base_url(cand.model.provider, self.env), cand.account.api_key(self.env),
                                  cand.model.model_id, messages, max_tokens, cand.model.request_defaults)

    async def _default_fetch(self, url: str) -> str:
        netsafe.check_url(url, **self._resolve)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as c:
            r = await c.get(url)
        if r.status_code != 200 or len(r.content) > INPUT_FETCH_MAX:
            raise ValueError(f"input ref returned HTTP {r.status_code} or is too large")
        return r.text

    # ---- one task ------------------------------------------------------
    async def run_task(self, row: dict, cand):
        s, now = self.store, self.store.clock
        tid, out = row["task_id"], json.loads(row["output"])
        mode = row["mode"]
        try:
            text = row["input_text"]
            if row["input_ref"]:
                try:
                    text = await self.fetch(row["input_ref"])
                except (ValueError, netsafe.UnsafeURL, httpx.HTTPError) as e:
                    return self._attempt_failed(tid, "provider_error", f"input ref: {e}")
            res = None
            est_in = max(1, row["context_tokens"] - out["max_tokens"])
            for strict in (False, True):
                t0 = time.monotonic()
                res = await self.caller(cand, build_messages(row["prompt"], text, out, strict), out["max_tokens"])
                lat = time.monotonic() - t0
                self.gate.record(cand, (res.input_tokens + res.output_tokens) or row["context_tokens"], mode, res.headers)
                ok, parsed = parse_output(res.content, out)
                self._perf(cand, row, res.input_tokens or est_in, "ok" if ok else
                           ("empty" if not res.content.strip() else "invalid_output"), lat, res.output_tokens)
                if ok:
                    return s.complete(tid, parsed, {"input_tokens": res.input_tokens,
                                                    "output_tokens": res.output_tokens}, cand.model.name)
                if out["format"] != "json":
                    break
            self._attempt_failed(tid, "invalid_output", parsed)
        except llmcall.ProviderError as e:
            if e.headers:
                self.gate.observe(cand, e.headers)
            est = max(1, row["context_tokens"] - out["max_tokens"])
            if e.kind in ("context_overflow", "server", "network"):
                self._perf(cand, row, est, {"context_overflow": "overflow", "server": "server",
                                            "network": "timeout"}[e.kind], None, 0)
            if e.kind == "rate_limit":
                self.gate.hold(cand, now() + (e.retry_after or 60), "429")
                s.retry_later(tid, 0, count_attempt=False)
            elif e.kind == "context_overflow":
                left = self.reg.capable(json.loads(row["needs"]), row["min_tier"], row["context_tokens"],
                                        row["max_cost_usd"], out["max_tokens"], cand.model.context_window + 1,
                                        cands=self.reg.candidates(self.env))
                if left:
                    s.retry_later(tid, 0, count_attempt=False, exclude_model=cand.model.name,
                                  min_context=cand.model.context_window + 1)
                else:
                    s.fail(tid, "context_overflow", e.message, retryable=False)
            else:
                if e.kind == "auth":
                    self.gate.hold(cand, now() + 3600, "auth", scope="account")
                self._attempt_failed(tid, "provider_error", str(e))
        except Exception as e:  # never let one task kill the worker
            log.warning("task %s crashed", tid, exc_info=True)
            self._attempt_failed(tid, "provider_error", f"{type(e).__name__}: {e}")

    def _perf(self, cand, row, input_tokens, outcome, latency, out_tokens):
        if self.perf:
            self.perf.record(cand.model.name, input_tokens, outcome, latency, out_tokens, row["task_id"], row["kind"])

    def _attempt_failed(self, tid, code, message):
        r = self.store.row(tid)
        if self.store.attempts_left(r):
            self.store.retry_later(tid, min(3600, 30 * 2 ** (r["attempts"] - 1)))
        else:
            self.store.fail(tid, code, message, retryable=code != "invalid_output")

    # ---- matching loop -------------------------------------------------
    async def tick(self):
        s = self.store
        now = s.clock()
        s.expire_due()
        queued = s._queued(now)
        recent = s._recent_runs(now)
        cands = sorted(self.reg.candidates(self.env), key=lambda c: TIERS[c.model.tier])  # small models first
        for cand in cands:
            acct = cand.account
            if self.busy.get(acct.name, 0) >= acct.max_concurrency:
                continue
            row = s.next_for(cand, now, queued, recent) if queued else None
            if row:
                claimed = s.claim(row["task_id"], cand)
                if claimed:
                    queued = [q for q in queued if q["task_id"] != row["task_id"]]
                    self._spawn(claimed, cand)
            elif self.gate.check(cand, 0, "idle", now).allowed and now - self._last_waste.get(cand.key, 0) >= 60:
                self._last_waste[cand.key] = now
                s.note_wasted(cand, now)

    def _spawn(self, row, cand):
        a = cand.account.name
        self.busy[a] = self.busy.get(a, 0) + 1

        async def go():
            try:
                await self.run_task(row, cand)
            finally:
                self.busy[a] -= 1
        t = asyncio.create_task(go())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def drain(self):
        while self._tasks:
            await asyncio.gather(*list(self._tasks))

    # ---- callbacks -----------------------------------------------------
    async def deliver_due(self):
        s, now = self.store, self.store.clock()
        with s._db() as c:
            rows = c.execute("SELECT * FROM deliveries WHERE status='pending' AND due_at<=? ORDER BY due_at LIMIT 50",
                             (now,)).fetchall()
        for d in rows:
            await self._deliver(d)

    async def _deliver(self, d):
        s = self.store
        body = d["body"].encode()
        ts = str(int(s.clock()))
        secret = s.client_secret(d["client_id"]).encode()
        sig = hmac.new(secret, ts.encode() + b"." + body, hashlib.sha256).hexdigest()
        headers = {"Content-Type": "application/json", "X-Intello-Event": d["event"],
                   "X-Intello-Delivery": f"{d['delivery_id']}:{d['tries'] + 1}", "X-Intello-Timestamp": ts,
                   "X-Intello-Signature": f"sha256={sig}"}
        status, detail = "pending", ""
        try:
            netsafe.check_url(d["url"], **self._resolve)  # re-check: DNS may have changed since submit
            async with httpx.AsyncClient(timeout=CALLBACK_TIMEOUT_S, follow_redirects=False,
                                         transport=self.transport) as c:
                r = await c.post(d["url"], content=body, headers=headers)
            if 200 <= r.status_code < 300:
                status, detail = "ok", f"HTTP {r.status_code}"
            else:
                detail = f"HTTP {r.status_code}"
        except netsafe.UnsafeURL as e:
            status, detail = "callback_failed", f"refused: {e}"
        except httpx.HTTPError as e:
            detail = type(e).__name__
        tries = d["tries"] + 1
        due = d["due_at"]
        if status == "pending":
            if tries > len(BACKOFF_S):
                status = "callback_failed"
            else:
                due = s.clock() + BACKOFF_S[tries - 1]
        with s._db() as c:
            c.execute("UPDATE deliveries SET status=?, tries=?, due_at=?, last_status=? WHERE id=?",
                      (status, tries, due, detail, d["id"]))

    # ---- probe ---------------------------------------------------------
    async def probe(self):
        """One 1-token call per account with no recent header observation, so the gate learns the
        provider's real remaining credit instead of idling on a pessimistic internal count."""
        if PROBE_HOURS <= 0:
            return
        now = self.store.clock()
        seen = set()
        for cand in sorted(self.reg.candidates(self.env), key=lambda c: (c.model.cost_in, TIERS[c.model.tier])):
            a = cand.account.name
            if a in seen:
                continue
            seen.add(a)
            last = max(self.gate.last_observed(a), self._last_probe.get(a, 0))
            if now - last < PROBE_HOURS * 3600 or not self.gate.check(cand, 1, "idle", now).allowed:
                continue
            self._last_probe[a] = now
            try:
                r = await self.caller(cand, [{"role": "user", "content": "ok"}], 1)
                self.gate.record(cand, r.input_tokens + r.output_tokens, "idle", r.headers)
            except llmcall.ProviderError as e:
                if e.headers:
                    self.gate.observe(cand, e.headers)
                if e.kind == "rate_limit":
                    self.gate.hold(cand, now + (e.retry_after or 60), "429")
                elif e.kind == "auth":   # bad key or no credit (401/402/403): park the whole account
                    self.gate.hold(cand, now + 3600, e.kind, scope="account")

    # ---- lifecycle -----------------------------------------------------
    async def run_forever(self):
        self.store.requeue_running()
        last_purge = 0.0
        while not self._stop:
            try:
                await self.tick()
                await self.deliver_due()
                await self.probe()
                if time.time() - last_purge > 3600:
                    self.store.purge()
                    last_purge = time.time()
            except Exception:
                log.warning("worker pass failed", exc_info=True)
            await asyncio.sleep(TICK_S)

    def stop(self):
        self._stop = True
