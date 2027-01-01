"""Task worker: matches free slots to queued tasks, runs them, delivers callbacks.

Failure semantics (feature request section 7):
  429 / retry-after        hold that model until the stated time; task re-queued, NOT an attempt
  5xx / network / 4xx      an attempt; exponential back-off per task
  context overflow         exclude that model and re-match to a larger window; none left -> failed
  invalid json / schema    one immediate retry with a stricter instruction, then an attempt
  restart                  running tasks go back to queued (TaskStore.requeue_running)
"""
import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import time
from urllib.parse import urljoin, urlsplit

import httpx
import jsonschema

from . import canary, llmcall, netsafe
from .log import log
from .registry import TIERS
from .quota import parse_duration
from .tasks import BACKOFF_S

TICK_S = float(os.environ.get("INTELLO_TASK_TICK", "2"))
OBJECTS = 5                      # after this many objects in a row a kind of task is taken to want one (json_mode)
WAKE_GAP_S = 0.2                 # at most five passes a second
STALLED_S = 60.0                 # no complete pass for this long: /ping and /health say so
PROBE_HOURS = float(os.environ.get("INTELLO_PROBE_HOURS", "6"))
CALLBACK_TIMEOUT_S = 10
PROBE_TIMEOUT_S = 20
CANARY_LOOK_S = 15          # looking which model is due means asking the gate about every one of them
CANARY_TIMEOUT_S = 120      # healthy models have taken 47 s for 100 tokens; two timeouts block a model for hours
HTTP_MAX_BYTES = 5_000_000
REASONING_HEADROOM = 2000     # extra max_tokens for a model seen to spend them on reasoning before it answers
# some public APIs ask for an identifying User-Agent; the operator may add a contact address, we never invent one
USER_AGENT = os.environ.get("INTELLO_USER_AGENT", "Lintello/1.0 (self-hosted API queue)")
INPUT_FETCH_MAX = 5_000_000

SYSTEM = ("You are completing a background task for another application. Follow the instruction exactly "
          "and output only the requested result, with no preamble.")


def build_messages(prompt: str, input_text: str | None, output: dict, strict: bool = False,
                   system: str | None = None, images: list = ()) -> list:
    user = prompt if not input_text else f"{prompt}\n\n---\n{input_text}"
    if output["format"] == "json":
        user += "\n\nReturn ONLY a single valid JSON value. No markdown fences, no commentary, no line breaks or indentation."
        if output.get("schema"):
            user += f"\nIt must validate against this JSON Schema:\n{json.dumps(output['schema'])}"
        if strict:
            user += "\nYour previous answer was not valid. Output raw JSON only, starting with { or [."
    elif strict:                # cut off: models repeat a long input at full length unless they know the limit
        user += (f"\n\nYour whole answer must be at most {max(1, int(output['max_tokens'] * 0.7))} words. "
                 "Keep what matters most and leave out the rest. "
                 "Keep to the language and the form asked for above.")       # without this line a French text got an English answer
    return [{"role": "system", "content": SYSTEM + (f"\n\n{system}" if system else "")},
            {"role": "user", "content": user if not images else [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in images]}]


def strip_reasoning(text: str) -> str:
    """Some models leak their reasoning; without a closing tag max_tokens ran out before the answer began."""
    return re.sub(r"^\s*<(think|thought|thinking)>.*?(</\1>\s*|\Z)", "", text, flags=re.S)


def _embedded_json(t: str):
    """The object or array inside a sentence ("Here is the JSON: ...") or a fence, if it is most of the answer."""
    start = min((i for i in (t.find("{"), t.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    try:
        val, end = json.JSONDecoder().raw_decode(t, start)
    except ValueError:
        return None
    return val if (end - start) * 2 > len(t) else None


def _starts_object(text: str) -> bool:
    """The JSON in a rejected answer was meant to be an object, not a list."""
    m = re.search(r"[\[{]", strip_reasoning(text))
    return bool(m) and m.group() == "{"


def parse_output(text: str, output: dict):
    """(ok, result dict or error message)."""
    text = strip_reasoning(text)
    if output["format"] == "text":
        return (True, {"text": text}) if text.strip() else (False, "empty answer")
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    t = m.group(1) if m else t
    try:
        val = json.loads(t)
    except ValueError as e:
        val = _embedded_json(t)
        if val is None:
            return False, f"not valid JSON: {e}; the answer starts with {t[:120]!r}"
    if output.get("schema"):
        try:
            jsonschema.validate(val, output["schema"])
        except jsonschema.ValidationError as e:
            return False, f"schema mismatch: {e.message}"
    return True, {"json": val}


def _graphql_limited(text) -> bool:
    """GraphQL APIs report throttling as HTTP 200 with an `errors` array."""
    try:
        errors = json.loads(text).get("errors") or []
    except (ValueError, TypeError, AttributeError):
        return False
    return bool(re.search(r"rate.?limit|too many requests|throttl", json.dumps(errors), re.I))


class TooLarge(Exception):
    pass


class Worker:
    def __init__(self, store, gate, registry, caller=None, transport=None, env=os.environ, fetch=None, perf=None,
                 resolver=None, http=None):
        self.store, self.gate, self.reg, self.env = store, gate, registry, env
        self.perf = perf
        self._resolve = {"resolve": resolver} if resolver else {}
        self.caller = caller or self._default_caller
        self.transport = transport      # httpx transport for callbacks (tests)
        self.fetch = fetch or self._default_fetch
        self.http = http or self._default_http
        self.judge = None               # marks a sample of the answers (judge.py)
        self.custodian = None           # daily review of the providers' model lists (custodian.py)
        self.http_transport = None      # httpx transport for upstream calls (tests)
        self.busy: dict[str, int] = {}
        self.headroom: dict[str, int] = perf.headroom() if perf else {}      # model -> extra max_tokens, learned from empty or starved answers
        self.objects: dict[tuple, int] = {}      # (client, kind) -> JSON answers in a row that were objects, though no one demanded it
        self._tasks: set = set()
        self.wake = asyncio.Event()     # a new task or a free slot: do not wait for the next pass
        self._last_waste: dict[str, float] = {}
        self._last_probe: dict[str, float] = {}
        store.slot_free = self.slot_free
        self._stop = False
        self._paused_until = 0.0
        self._probing = False
        self._canary_looked = 0.0
        self.last_pass: float | None = None     # end of the last complete pass (None: the loop has not started)

    # ---- provider call -------------------------------------------------
    async def _default_caller(self, cand, messages, max_tokens, temperature=None, json_mode=False):
        defaults = dict(cand.model.request_defaults, **({} if temperature is None else {"temperature": temperature}),
                        **({"response_format": {"type": "json_object"}} if json_mode else {}))
        return await llmcall.chat(self.reg.base_url(cand.model.provider, self.env), cand.account.api_key(self.env),
                                  cand.model.model_id, messages, max_tokens, defaults,
                                  timeout=self._time_limit(cand, max_tokens))

    def _time_limit(self, cand, max_tokens: int, mode: str = "idle") -> float:
        full = max(120, max_tokens / 20)                 # the slowest useful models write 20 to 30 tokens a second
        if not self.perf or self.gate.pacer.state(cand.key).get("failures_in_a_row"):       # after a failure it may just be slow
            return full
        return min(full, self.perf.hung_after(cand.model.name, max_tokens, mode == "interactive") or full)

    async def _call(self, cand, messages, max_tokens, mode, **extra):
        call = self.caller(cand, messages, max_tokens, **extra)
        if mode != "interactive":
            return await call
        limit = self._time_limit(cand, max_tokens, mode)
        try:
            return await asyncio.wait_for(call, limit)
        except asyncio.TimeoutError:
            raise llmcall.ProviderError("network", 0, f"no answer in {limit:.0f} s")

    async def _default_fetch(self, url: str) -> str:
        netsafe.check_url(url, **self._resolve)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as c:
            r = await c.get(url)
        if r.status_code != 200 or len(r.content) > INPUT_FETCH_MAX:
            raise ValueError(f"input ref returned HTTP {r.status_code} or is too large")
        return r.text

    # ---- one task ------------------------------------------------------
    async def _default_http(self, method, url, params, body, headers, form=None, timeout=30):
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, transport=self.http_transport) as c:
            async with c.stream(method, url, params=params, json=body, data=form, headers=headers) as r:
                buf = bytearray()
                async for part in r.aiter_bytes():
                    buf += part
                    if len(buf) > HTTP_MAX_BYTES:
                        raise TooLarge(f"answer over {HTTP_MAX_BYTES} bytes")
                r._content = bytes(buf)
                ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
                binary = bool(ctype) and not (ctype.startswith("text/") or ctype.endswith(("json", "xml", "javascript"))
                                              or ctype == "application/x-www-form-urlencoded")
                return r.status_code, {k.lower(): v for k, v in r.headers.items()}, bytes(buf) if binary else r.text

    async def _fetch_upstream(self, up, spec, params, headers, secret_names):
        """The call, following redirects only to the upstream's own host or the hosts its registry entry allows, and
        without the credential when the host changes."""
        url, method = self.reg.upstream_url(up, self.env).rstrip("/") + spec["path"], spec["method"]
        home = urlsplit(url).hostname
        extra = {"form": spec["form"]} if spec.get("form") is not None else {}
        if up.get("timeout_s"):
            extra["timeout"] = up["timeout_s"]
        for _ in range(5):
            status, h, data = await self.http(method, url, params, spec["body"], headers, **extra)
            loc = h.get("location") or h.get("Location")
            if status not in (301, 302, 303, 307, 308) or not loc or method != "GET":
                break
            nxt = urljoin(url, loc)
            host = urlsplit(nxt).hostname or ""
            if urlsplit(nxt).scheme not in ("http", "https") or not (
                    host == home or any(host == d or host.endswith("." + d) for d in up.get("redirect_hosts", []))):
                break                                # not an allowed target: the client gets the redirect as data
            if host != home:
                headers = {k: v for k, v in headers.items() if k not in secret_names}
            url, params = nxt, None                  # the location carries its own query
        return status, h, data

    async def run_http(self, row: dict, cand):
        """A task against an upstream API: throttled by the gate like a model call, answer returned as data."""
        s, now = self.store, self.store.clock
        tid, mode = row["task_id"], row["mode"]
        up = self.reg.upstreams[cand.model.model_id]
        spec = json.loads(row["input_text"])
        params, headers = dict(spec["query"]), {"Accept": "application/json", "User-Agent": USER_AGENT,
                                                **up.get("headers", {})}
        secret_names = ()
        key, auth = cand.account.api_key(self.env), up.get("auth", {})
        if key:
            if auth.get("in") == "header":
                headers[auth["name"]] = auth.get("prefix", "") + key
                secret_names = (auth["name"],)
            else:
                params[auth.get("name", "key")] = key
        try:
            status, h, text = await self._fetch_upstream(up, spec, params, headers, secret_names)
        except TooLarge as e:
            self.gate.record(cand, 1, mode)
            return s.fail(tid, "response_too_large", str(e), retryable=False)
        except httpx.HTTPError as e:
            self.gate.failed(cand, None, "timeout")
            return self._attempt_failed(tid, "provider_error", type(e).__name__)
        low = text[:400].lower() if isinstance(text, str) else ""
        in_body = up.get("graphql_read_only") and _graphql_limited(text)
        if status == 429 or in_body or (status == 403 and ("quota" in low or "ratelimit" in low or "rate limit" in low)):
            wait = parse_duration((h.get("retry-after") or h.get("Retry-After"))) or (3600 if status == 403 else 60)
            log.info("refused: %s retry_after=%s %s", cand.key, wait, low[:300])
            reset = llmcall.stated_reset(text, now()) if isinstance(text, str) else None
            if reset:                            # the day is used up: wait for the new one, our pace was not the cause
                wait = max(reset - now(), 60)
            else:
                self.gate.failed(cand, wait, str(status))
            self.gate.hold(cand, now() + wait, "rate limit in answer" if in_body else str(status))
            return s.retry_later(tid, 0, count_attempt=False)
        if status >= 500:
            self.gate.failed(cand, None, f"HTTP {status}")
            if status == 529 and mode != "interactive":         # overloaded: the task waits (some sites answer a bad request with 503)
                return s.retry_later(tid, 0, count_attempt=False)
            return self._attempt_failed(tid, "provider_error", f"upstream HTTP {status}")
        self.gate.record(cand, 1, mode, h)       # provider-counted, including 4xx answers
        self.gate.succeeded(cand)
        if isinstance(text, bytes):
            res = {"http": {"status": status, "content_type": h["content-type"].split(";")[0], "bytes": len(text),
                            "base64": base64.b64encode(text).decode()}}
        else:
            try:
                res = {"http": {"status": status, "json": json.loads(text)}}
            except ValueError:
                res = {"http": {"status": status, "text": text}}
        if status == 200 and up.get("cache_ttl_s") and spec["method"] == "GET":
            s.cache_http(row, res, up["cache_ttl_s"])
        s.complete(tid, res, {"input_tokens": 0, "output_tokens": 0}, cand.model.name)

    async def run_task(self, row: dict, cand):
        if cand.model.kind == "http":
            return await self.run_http(row, cand)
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
            images = s.images(tid) if "vision" in row["needs"] else []
            res = None
            est_in = max(1, row["context_tokens"] - out["max_tokens"])
            more = 0
            # an answer that is useless when cut off gets its extra room at once, unless a token limit would refuse the call
            room = REASONING_HEADROOM if (out.get("complete") or out["format"] == "json") and (
                est_in + out["max_tokens"] + REASONING_HEADROOM <= cand.max_call_tokens) else 0
            for strict in (False, True):
                t0 = time.monotonic()
                if strict:
                    self.gate.started(cand)
                extra = {} if row["temperature"] is None else {"temperature": row["temperature"]}
                if cand.model.json_mode and out["format"] == "json" and (
                        (out.get("schema") or {}).get("type") == "object" or not out.get("schema") and (
                            self.objects.get((row["client_id"], row["kind"]), 0) >= OBJECTS or res and _starts_object(res.content))):
                    extra["json_mode"] = True
                cap = min(out["max_tokens"] + max(room, self.headroom.get(cand.model.name, 0)) + more,
                          max(out["max_tokens"], cand.model.max_output_tokens))
                res = await self._call(cand, build_messages(row["prompt"], text, out, strict, row["system"], images), cap, mode, **extra)
                lat = time.monotonic() - t0
                self.gate.record(cand, (res.input_tokens + res.output_tokens) or row["context_tokens"], mode, res.headers,
                                 out_tokens=res.output_tokens or None)
                self.gate.succeeded(cand)
                ok, parsed = parse_output(res.content, out)
                blank = not strip_reasoning(res.content).strip()
                # cut off with less than half the limit written: hidden reasoning took the rest
                starved = blank or (res.cut and 0 < res.output_tokens < cap / 2)
                learn = starved and cand.model.name not in self.headroom
                if ok and res.cut and (out.get("complete") or (learn and not strict)):
                    ok, parsed = False, "answer cut off at max_tokens"
                self._perf(cand, row, res.input_tokens or est_in, "empty" if blank else "truncated" if res.cut and
                           out["format"] == "text" else "ok" if ok else "invalid_output", lat, res.output_tokens,
                           len(strip_reasoning(res.content).strip()), None if ok else parsed)
                if ok:
                    if out["format"] == "json" and not out.get("schema") and row["kind"] != "default" and "json_mode" not in extra:
                        k = (row["client_id"], row["kind"])
                        self.objects[k] = self.objects.get(k, 0) + 1 if isinstance(parsed["json"], dict) else 0
                    s.complete(tid, parsed, {"input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                             **({"truncated": True} if res.cut else {})}, cand.model.name)
                    if self.judge:
                        self.judge.after(row, text, parsed, cand.model.name)
                    return
                again = room and res.cut and not blank and out["format"] == "text"         # it had the room: now it is told the length
                fits = est_in + cap + REASONING_HEADROOM <= cand.max_call_tokens
                more = REASONING_HEADROOM if res.cut and not blank and not learn and (fits or not again) else 0       # asking again with the same cap would be cut again
                if learn:
                    self.headroom[cand.model.name] = REASONING_HEADROOM
                    if self.perf:
                        self.perf.learn_headroom(cand.model.name, REASONING_HEADROOM)
                elif out["format"] != "json" and (blank or not res.cut):
                    break
                if room and (blank or res.cut) and not again:            # it had the extra room already
                    break
            if blank and len(json.loads(row["excluded_models"])) < 2 and self._others_left(row, out, cand):
                # nothing to deliver: the model's fault, so another model tries at once and no attempt is used
                return s.retry_later(tid, 0, count_attempt=False, exclude_model=cand.model.name)
            self._attempt_failed(tid, "invalid_output", parsed, row=row, out=out, cand=cand)
        except llmcall.ProviderError as e:
            if e.headers:
                self.gate.observe(cand, e.headers)
            est = max(1, row["context_tokens"] - out["max_tokens"])
            too_much_output = e.kind == "too_large" and "output tokens" in e.message      # says nothing about the input size
            if e.kind in ("context_overflow", "too_large", "server", "network") and not too_much_output:
                self._perf(cand, row, est, {"context_overflow": "overflow", "too_large": "overflow", "server": "server",
                                            "network": "timeout"}[e.kind], None, 0, detail=e.message)
            if e.kind in ("server", "network"):
                self.gate.failed(cand, None, {"server": f"HTTP {e.status}", "network": "timeout"}[e.kind])
            if e.kind == "rate_limit":
                self.gate.refused(cand, e)
                s.retry_later(tid, 0, count_attempt=False)
            elif e.status in (503, 529) and row["mode"] != "interactive":   # overloaded: the model cools down, the task waits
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
            elif e.kind in ("too_large", "content_refused"):       # waiting never helps: another model, or tell the client
                if self._others_left(row, out, cand):
                    s.retry_later(tid, 0, count_attempt=False, exclude_model=cand.model.name)
                else:
                    s.fail(tid, "request_too_large" if e.kind == "too_large" else e.kind, e.message, retryable=False)
            elif e.kind in ("model_gone", "no_quota", "no_access"):
                # a retired model (or one with no free quota) is not the task's fault: park it for a day, no attempt used
                self.gate.hold(cand, now() + 86400, e.kind)
                if s.canary:            # stays out of matching after the hold, until a canary passes
                    s.canary.record(cand, False, e.message, definitive=True)
                if row["affinity"] == "require" and s._pin(row) == cand.model.name:
                    s.fail(tid, "pinned_model_unavailable", f"{cand.model.name} is unusable ({e.kind}); restart group "
                           f"{row['grp']!r} on another model (PUT /groups/{row['grp']})", retryable=False)
                elif self._others_left(row, out, cand):
                    s.retry_later(tid, 0, count_attempt=False, exclude_model=cand.model.name)
                else:
                    s.fail(tid, "no_capable_model", f"{cand.model.name} is gone and no other model fits", retryable=False)
            elif e.kind == "network" and s.row(tid)["attempts"] == 1 < row["max_attempts"]:
                # at once again, on another model: on the same one 13 of 103 second tries hung too, elsewhere 2 of 170
                other = row["affinity"] == "none" and self._others_left(row, out, cand)
                s.retry_later(tid, 0, exclude_model=cand.model.name if other else None)
            else:
                if e.kind == "auth":
                    self._park_account(cand, e)
                self._attempt_failed(tid, "provider_error", str(e), row=row, out=out, cand=cand)
        except Exception as e:  # never let one task kill the worker
            log.warning("task %s crashed", tid, exc_info=True)
            self._attempt_failed(tid, "provider_error", f"{type(e).__name__}: {e}")

    def _park_account(self, cand, e):
        """Bad key or no credit (401/402/403): park the whole account, and say what the provider answered."""
        self.gate.hold(cand, self.store.clock() + llmcall.auth_hold_seconds(e), "auth", scope="account")
        log.warning("account %s parked after %s: %s", cand.account.name, cand.model.name, e)

    def _perf(self, cand, row, input_tokens, outcome, latency, out_tokens, chars=None, detail=None):
        if self.perf:
            self.perf.record(cand.model.name, input_tokens, outcome, latency, out_tokens, row["task_id"], row["kind"], chars, detail)

    def _others_left(self, row, out, cand) -> bool:
        """Another model that the matcher itself would accept for this task (filters, exclusions, quality...)."""
        return any(c.model.name != cand.model.name and self.store.static_ok(row, c)
                   for c in self.reg.candidates(self.env))

    def _attempt_failed(self, tid, code, message, row=None, out=None, cand=None):
        r = self.store.row(tid)
        if self.store.attempts_left(r):
            # prefer a different capable model for the next attempt, when there is one
            other = cand is not None and row["affinity"] != "require" and self._others_left(row, out, cand)
            self.store.retry_later(tid, min(3600, 30 * 2 ** (r["attempts"] - 1)),
                                   exclude_model=cand.model.name if other else None)
        else:
            self.store.fail(tid, code, message, retryable=code != "invalid_output")

    # ---- matching loop -------------------------------------------------
    def slot_free(self, cand, idle: bool = False) -> bool:
        """May one more call start on this account? Idle work leaves the last of several slots to the other modes."""
        return self.busy.get(cand.account.name, 0) < (cand.account.idle_slots if idle else cand.account.max_concurrency)

    async def tick(self):
        s = self.store
        now = s.clock()
        s.expire_due()
        s.sweep_pinned(now)
        if self.paused():
            return
        queued = s._queued(now)
        recent = s._recent_runs(now)
        cands = sorted(self.reg.candidates(self.env), key=lambda c: (TIERS[c.model.tier], c.credits(1000)))  # small, then cheap models first
        begun = set()
        with self.gate.one_pass():
            for i, cand in enumerate(cands):
                acct = cand.account
                if not self.slot_free(cand):
                    continue
                idle_ok = self.slot_free(cand, idle=True)
                waiting = queued if idle_ok else [q for q in queued if q["mode"] != "idle"]
                row = s.next_for(cand, now, waiting, recent) if waiting else None
                if row:
                    # the account's slot goes to the most important task that any of its models can start, and for equal ones to
                    # a much faster model that is as good: a later candidate takes its own
                    rank = lambda r: round(s.effective_priority(r, now, recent))
                    if any(o.account is acct and (r := s.next_for(o, now, waiting, recent)) and (
                            rank(r) > rank(row) or rank(r) == rank(row) and s.much_faster(o, cand, row)) for o in cands[i + 1:]):
                        continue
                    last = self.busy.get(acct.name, 0) + 1 >= (acct.idle_slots if row["mode"] == "idle" else acct.max_concurrency)
                    if last and any(o.account is acct and s.faster_soon(o, cand, row, now, o.key in begun) for o in cands):
                        continue
                    claimed = s.claim(row["task_id"], cand)
                    if claimed:
                        queued = [q for q in queued if q["task_id"] != row["task_id"]]
                        self._spawn(claimed, cand)
                        begun.add(cand.key)
                        self.wake.set()             # one task per model and pass: the next pass may start more
                elif idle_ok and cand.model.kind == "llm" and self.gate.check(cand, 0, "idle", now).allowed and now - self._last_waste.get(cand.key, 0) >= 60:
                    self._last_waste[cand.key] = now
                    s.note_wasted(cand, now)

    def _spawn(self, row, cand):
        a = cand.account.name
        self.busy[a] = self.busy.get(a, 0) + 1
        self.gate.started(cand)
        pace = self.gate.pacer.state(cand.key).get("current_interval_s")
        if pace and pace < 60:                      # look again when it may start its next call, not at the next tick
            asyncio.get_running_loop().call_later(pace + 0.01, self.wake.set)

        async def go():
            try:
                await self.run_task(row, cand)
            finally:
                self.busy[a] -= 1
                self.wake.set()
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

    def _signed_headers(self, secret: str, body: bytes, event: str, delivery: str) -> dict:
        ts = str(int(self.store.clock()))
        sig = hmac.new(secret.encode(), ts.encode() + b"." + body, hashlib.sha256).hexdigest()
        return {"Content-Type": "application/json", "X-Intello-Event": event, "X-Intello-Delivery": delivery,
                "X-Intello-Timestamp": ts, "X-Intello-Signature": f"sha256={sig}"}

    async def test_delivery(self, client: dict, url: str) -> dict:
        """Send one signed sample `task.done` to `url` right now (not stored, not retried)."""
        netsafe.check_url(url, **self._resolve)
        body = json.dumps({"event": "task.test", "attempt": 1, "task_id": "tsk_test", "kind": "callback-test",
                           "key": None, "status": "done", "result": {"text": "sample"}, "model_used": "none",
                           "usage": {"input_tokens": 0, "output_tokens": 0}, "attempts": 1, "error": None,
                           "metadata": {"test": True}}).encode()
        headers = self._signed_headers(self.store.client_secret(client["client_id"]), body, "task.test",
                                       f"test-{os.urandom(4).hex()}:1")
        try:
            async with httpx.AsyncClient(timeout=CALLBACK_TIMEOUT_S, follow_redirects=False,
                                         transport=self.transport) as c:
                r = await c.post(url, content=body, headers=headers)
            return {"delivered": 200 <= r.status_code < 300, "http_status": r.status_code,
                    "signed": f"HMAC-SHA256(callback_secret, timestamp + '.' + raw_body); timestamp {headers['X-Intello-Timestamp']}"}
        except httpx.HTTPError as e:
            return {"delivered": False, "http_status": None, "error": type(e).__name__}

    async def _deliver(self, d):
        s = self.store
        body = d["body"].encode()
        headers = self._signed_headers(s.client_secret(d["client_id"]), body, d["event"],
                                       f"{d['delivery_id']}:{d['tries'] + 1}")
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
            if a in seen or cand.model.kind != "llm":
                continue
            seen.add(a)
            last = max(self.gate.last_observed(a), self._last_probe.get(a, 0))
            if now - last < PROBE_HOURS * 3600 or not self.gate.check(cand, 1, "idle", now).allowed:
                continue
            self._last_probe[a] = now
            self.gate.mark_probed(a, now)          # persisted: a restart does not re-probe everything
            self.gate.started(cand)
            try:
                r = await asyncio.wait_for(self.caller(cand, [{"role": "user", "content": "ok"}], 1), PROBE_TIMEOUT_S)
                self.gate.record(cand, r.input_tokens + r.output_tokens, "idle", r.headers)
            except asyncio.TimeoutError:
                self.gate.failed(cand, None, "probe timeout")
            except llmcall.ProviderError as e:
                if e.headers:
                    self.gate.observe(cand, e.headers)
                if e.kind == "rate_limit":
                    self.gate.refused(cand, e)
                elif e.kind == "auth":   # bad key or no credit (401/402/403): park the whole account
                    self._park_account(cand, e)

    # ---- canaries --------------------------------------------------------
    async def run_canary(self):
        """Check at most one model per pass (canary.py). A busy account is left alone: clients go first."""
        s, now = self.store, self.store.clock()
        cand = next((c for c in s.canary.due(self.reg.candidates(self.env), now)
                     if self.busy.get(c.account.name, 0) < c.account.max_concurrency), None) if s.canary else None
        if not cand:
            return
        a, t0 = cand.account.name, time.monotonic()
        self.busy[a] = self.busy.get(a, 0) + 1
        self.gate.started(cand)
        ok, outcome, detail, tok = False, "server", "", (0, 0)
        try:
            r = await asyncio.wait_for(self.caller(cand, build_messages(canary.PROMPT, None, canary.OUTPUT),
                                                   canary.OUTPUT["max_tokens"]), CANARY_TIMEOUT_S)
            tok = (r.input_tokens, r.output_tokens)
            self.gate.record(cand, sum(tok) or canary.TOKENS, "idle", r.headers, out_tokens=tok[1] or None)
            self.gate.succeeded(cand)
            parsed_ok, parsed = parse_output(r.content, canary.OUTPUT)
            ok = parsed_ok and parsed["json"] == canary.EXPECTED
            outcome = "ok" if ok else "empty" if not r.content.strip() else "invalid_output"
            detail = "" if ok else f"wrong answer: {r.content.strip()[:120]!r}"
        except asyncio.TimeoutError:
            outcome, detail = "timeout", f"no answer in {CANARY_TIMEOUT_S} s"
        except llmcall.ProviderError as e:
            if e.headers:
                self.gate.observe(cand, e.headers)
            if e.kind == "rate_limit":              # says nothing about the model: cool down and try again later
                self.gate.refused(cand, e)
                return
            if e.kind == "auth":
                self._park_account(cand, e)
                return
            detail = str(e)
            if e.kind in ("model_gone", "no_quota", "no_access"):
                self.gate.hold(cand, now + 86400, e.kind)
                s.canary.record(cand, False, detail, definitive=True)
                log.warning("canary: %s blocked (%s)", cand.key, e.kind)
                return
        finally:
            self.busy[a] -= 1
        s.canary.record(cand, ok, detail)
        if self.perf:
            self.perf.record(cand.model.name, tok[0] or 100, outcome, time.monotonic() - t0, tok[1], None, "canary")
        if not ok:
            log.warning("canary: %s failed: %s", cand.key, detail)

    async def _probe_bg(self):
        try:
            await self.probe()
            if self.store.clock() - self._canary_looked >= CANARY_LOOK_S:
                self._canary_looked = self.store.clock()
                await self.run_canary()
            if self.custodian:
                await self.custodian.run_if_due()
        except Exception:
            log.warning("probe failed", exc_info=True)
        finally:
            self._probing = False

    # ---- lifecycle -----------------------------------------------------
    async def run_forever(self):
        self.store.requeue_running()
        self.last_pass = self.store.clock()
        last_purge = took = 0.0
        while not self._stop:
            began = time.monotonic()
            try:
                await self.tick()
                took = time.monotonic() - began
                await self.deliver_due()
                self.last_pass = self.store.clock()
                if not self._probing:                  # never let a slow provider block matching
                    self._probing = True
                    t = asyncio.create_task(self._probe_bg())
                    self._tasks.add(t)
                    t.add_done_callback(self._tasks.discard)
                if time.time() - last_purge > 3600:
                    self.store.purge()
                    last_purge = time.time()
            except Exception:
                log.warning("worker pass failed", exc_info=True)
            try:
                await asyncio.wait_for(self.wake.wait(), TICK_S)
                await asyncio.sleep(max(WAKE_GAP_S, took))      # one thread: the API gets as much of it as the matcher
            except asyncio.TimeoutError:
                pass
            self.wake.clear()

    def problem(self) -> str | None:
        idle = self.store.clock() - self.last_pass if self.last_pass else 0
        return f"no complete worker pass for {idle:.0f} s: tasks are accepted but not started" if idle > STALLED_S else None

    def paused(self) -> bool:
        return self.store.clock() < self._paused_until

    def pause(self):
        """Before a restart: start no new calls, so the running ones can finish. Ends by itself if no restart comes."""
        self._paused_until = self.store.clock() + 120

    def stop(self):
        self._stop = True
