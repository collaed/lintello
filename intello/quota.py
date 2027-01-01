"""Quota gate — one shared, persistent view of what each account may still spend.

Keyed by account (API key), never by client, so every client draws on one budget.
Each limit is a Rule (see registry.py):

  rolling   sliding window, refills continuously (100/day = one every 864 s)
  fixed     calendar window that resets at a wall-clock time in a timezone
  interval  at most one request per N seconds

Three call modes compete for the same budget:

  interactive  may spend everything
  normal       must leave the interactive reserve untouched
  idle         as normal, and only spends capacity that would otherwise be lost:
               rolling/fixed: when remaining/amount is above a threshold that falls
               to 0 as a fixed window approaches its reset; interval: when ready.

Provider response headers (x-ratelimit-remaining-*, retry-after) override the local
count: the lower of the two wins. State is SQLite so it survives restarts.
"""
import os
import re
import sqlite3
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time as dtime, timedelta
from functools import wraps
from zoneinfo import ZoneInfo

from .log import log
from .pacer import Pacer
from .registry import TOKEN_ESTIMATE_SLACK

DB_PATH = os.environ.get("QUOTA_DB", "/data/quota.db")
STATED_DAYS = 7       # a daily limit read from a refusal replaces the declared one this long, then the declared one is tried again
RESERVE_MAX = {86400: 40, 3600: 8, 60: 2}  # rolling window of at least so many seconds: requests kept for interactive
                       # calls, at most; such a window never gives unused ones back
IDLE_SPARE = 0.08     # idle leaves this much more than the reserve and the demand seen
IDLE_DEMAND = 0.4     # the share of the other modes' recent use that idle leaves free
PACE_PROOF_S = 6 * 3600    # a pace that worked this recently is not blamed for a refusal at half of it
KEEP_S = 32 * 86400  # longest window (month) plus slack
HEADER_TTL_S = 300   # how long a header reading without a reset time stays authoritative


@dataclass
class Decision:
    allowed: bool
    wait_until: float | None = None   # earliest time it could pass; None = never / unknown
    reasons: list = field(default_factory=list)
    source: str = "counted"
    blocking: list = field(default_factory=list)   # the limits in the way, as data


def parse_duration(v) -> float | None:
    """'2m59.56s', '1h2m', '45s', '20ms', '120' -> seconds."""
    if v is None:
        return None
    s = str(v).strip().lower()
    try:
        return float(s)
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", s)
    if not parts:
        return None
    mult = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * mult[u] for n, u in parts)


def fixed_bounds(rule, now: float) -> tuple[float, float]:
    """(start, next_reset) of the calendar window containing `now`."""
    tz = ZoneInfo(rule.reset_tz)
    hh, mm = (int(x) for x in rule.reset_at.split(":"))
    local = datetime.fromtimestamp(now, tz)
    at = dtime(hh, mm)
    if rule.window_s >= 28 * 86400:  # month: resets on the 1st
        y, m = local.year, local.month
        start = datetime.combine(date(y, m, 1), at, tz)
        if start > local:
            y, m = (y, m - 1) if m > 1 else (y - 1, 12)
            start = datetime.combine(date(y, m, 1), at, tz)
        ny, nm = (y, m + 1) if m < 12 else (y + 1, 1)
        return start.timestamp(), datetime.combine(date(ny, nm, 1), at, tz).timestamp()
    if rule.window_s >= 86400:  # day
        d = local.date()
        start = datetime.combine(d, at, tz)
        if start > local:
            d -= timedelta(days=1)
            start = datetime.combine(d, at, tz)
        return start.timestamp(), datetime.combine(d + timedelta(days=1), at, tz).timestamp()
    start = (now // rule.window_s) * rule.window_s  # minute / hour: epoch aligned
    return start, start + rule.window_s


UNUSABLE = ("model_gone", "no_quota", "no_access", "auth")   # hold reasons that waiting does not cure, unlike a 429


def _once_per_pass(fn):
    """Inside Gate.one_pass() the same question about a candidate is answered from memory."""
    @wraps(fn)
    def ask(self, cand, *args):
        if self._memo is None:
            return fn(self, cand, *args)
        return self.once((fn.__name__, cand.key, *args), lambda: fn(self, cand, *args))
    return ask


class Gate:
    _memo: dict | None = None
    _conn = None             # the open connection of one_pass(), shared with the pacer (same file)

    def __init__(self, registry, db_path: str | None = None, clock=time.time, env=os.environ):
        self.reg = registry
        self.db_path = db_path or DB_PATH
        self.clock = clock
        self.env = env
        d = registry.defaults
        self.pacer = Pacer(self.db_path, clock)
        self.threshold = float(d.get("idle_pressure_threshold", 0.6))
        self.reserve = float(d.get("interactive_reserve", 0.2))
        self._begun, self._since = {}, clock()      # account -> latest call starts, complete from _since on
        self._init()

    # ---- storage -------------------------------------------------------
    @contextmanager
    def _db(self):
        if self._conn:
            yield self._conn
            self._conn.commit()
            return
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def one_pass(self, memo: dict | None = None):
        """For the matcher, which asks about every task, model and account without a pause: nothing changes meanwhile, so
        each fact is read from the database once and not once per task, over one connection (opening one takes
        forty times as long as a query). `memo`: facts to go on with, only for questions about the same moment."""
        with self._db() as c:
            self._memo, self._conn, self.pacer._conn = {} if memo is None else memo, c, c
            try:
                yield
            finally:
                self._memo = self._conn = self.pacer._conn = None

    def once(self, key: tuple, fn):
        """fn(), or inside one_pass() its first answer for this key."""
        memo = self._memo
        if memo is None:
            return fn()
        if key not in memo:
            memo[key] = fn()
        return memo[key]

    def _init(self):
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL, model TEXT NOT NULL,
                ts REAL NOT NULL, tokens INTEGER NOT NULL, mode TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS usage_acct ON usage(account, ts)")
            if "credits" not in {r["name"] for r in c.execute("PRAGMA table_info(usage)")}:
                c.execute("ALTER TABLE usage ADD COLUMN credits REAL DEFAULT 0")
            c.execute("""CREATE TABLE IF NOT EXISTS holds (
                account TEXT NOT NULL, model TEXT NOT NULL, until REAL NOT NULL, reason TEXT,
                PRIMARY KEY (account, model))""")
            c.execute("""CREATE TABLE IF NOT EXISTS stated_limits (account TEXT NOT NULL, model TEXT NOT NULL,
                per_day REAL NOT NULL, ts REAL NOT NULL, PRIMARY KEY (account, model))""")
            self._stated = {(r["account"], r["model"]): (r["per_day"], r["ts"]) for r in c.execute("SELECT * FROM stated_limits")}
            c.execute("CREATE TABLE IF NOT EXISTS probes (account TEXT PRIMARY KEY, ts REAL NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS claims (account TEXT PRIMARY KEY, ts REAL NOT NULL)")
            c.execute("""CREATE TABLE IF NOT EXISTS obs (
                account TEXT NOT NULL, model TEXT NOT NULL, remaining_requests REAL, remaining_tokens REAL,
                reset_requests_at REAL, reset_tokens_at REAL, observed_at REAL NOT NULL,
                PRIMARY KEY (account, model))""")

    # ---- recording -----------------------------------------------------
    def record(self, cand, tokens: int = 0, mode: str = "idle", headers: dict | None = None, now=None,
               out_tokens: int | None = None):
        now = self.clock() if now is None else now
        with self._db() as c:
            c.execute("INSERT INTO usage (account, model, ts, tokens, mode, credits) VALUES (?,?,?,?,?,?)",
                      (cand.account.name, cand.quota_model, now, int(tokens), mode, cand.credits(tokens, out_tokens)))
            c.execute("DELETE FROM usage WHERE ts < ?", (now - KEEP_S,))
        if headers:
            self.observe(cand, headers, now)

    def observe(self, cand, headers: dict, now=None):
        """Store provider-reported remaining credit (works on 429 responses too)."""
        if cand.account.ignore_headers:
            return
        now = self.clock() if now is None else now
        h = {k.lower(): v for k, v in headers.items()}
        rr = _num(h.get("x-ratelimit-remaining-requests"))
        rt = _num(h.get("x-ratelimit-remaining-tokens"))
        dr = parse_duration(h.get("x-ratelimit-reset-requests"))
        dt = parse_duration(h.get("x-ratelimit-reset-tokens"))
        if rr is None and rt is None:
            return
        with self._db() as c:
            c.execute("""INSERT INTO obs VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(account, model) DO UPDATE SET remaining_requests=excluded.remaining_requests,
                remaining_tokens=excluded.remaining_tokens, reset_requests_at=excluded.reset_requests_at,
                reset_tokens_at=excluded.reset_tokens_at, observed_at=excluded.observed_at""",
                      (cand.account.name, cand.quota_model, rr, rt,
                       now + dr if dr is not None else None, now + dt if dt is not None else None, now))

    def hold(self, cand, until: float, reason: str = "429", scope: str = "model"):
        model = {"model": cand.model.name, "quota": cand.quota_model}.get(scope, "")
        with self._db() as c:
            c.execute("""INSERT INTO holds VALUES (?,?,?,?) ON CONFLICT(account, model)
                DO UPDATE SET until=excluded.until, reason=excluded.reason""",
                      (cand.account.name, model, until, reason))

    def refused(self, cand, e, now=None):
        """A 429. If it says that the daily limit is reached, remember that limit and wait for the reset: our pace was not
        the cause. Anything else is a matter of pace."""
        now = self.clock() if now is None else now
        log.info("refused: %s retry_after=%s %s", cand.key, e.retry_after, e.message[:300])
        if e.account:
            self.hold(cand, now + e.retry_after, "429", "account")
            return
        wait = e.retry_after or 60
        if (e.daily_limit or wait > 3600) and any(r.mode == "fixed" and now - fixed_bounds(r, now)[0] < 3600 for r, _ in self._rules(cand)):
            wait = min(wait, 120)       # the provider still counts the old day: a new one is hardly used up within the hour
        if e.daily_limit:
            self._stated[(cand.account.name, cand.quota_model)] = (e.daily_limit, now)
            with self._db() as c:
                c.execute("INSERT OR REPLACE INTO stated_limits VALUES (?,?,?,?)", (cand.account.name, cand.quota_model, e.daily_limit, now))
        elif "daily free allocation" not in e.message.lower():      # Cloudflare's daily allowance
            self.failed(cand, e.retry_after and min(e.retry_after, wait), "429", now)
        self.hold(cand, now + wait, "429", "quota")

    def release(self, account: str, model: str | None = None) -> int:
        """Operator override: lift the holds of an account (e.g. credit was topped up), or of one of its models, and the
        pause of the pacer that began with the same refusal."""
        m = self.reg.models.get(model)
        with self._db() as c:
            c.execute("UPDATE pacing SET cooldown_until=0, in_a_row=0 WHERE key=? OR (? IS NULL AND substr(key, 1, ?)=?)",
                      (f"{account}/{model}", model, len(account) + 1, account + "/"))
            return c.execute("DELETE FROM holds WHERE account=? AND (? IS NULL OR model IN (?, ?))",
                             (account, model, model, m.quota_of if m else None)).rowcount

    def claimed(self, account: str):
        """A person has claimed the account's allowance of the day at the provider."""
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO claims VALUES (?, ?)", (account, self.clock()))
        self.release(account)

    @_once_per_pass
    def held_until(self, cand, now=None) -> float | None:
        now = self.clock() if now is None else now
        with self._db() as c:
            rows = c.execute("SELECT until FROM holds WHERE account=? AND model IN (?, ?, '') AND until > ?",
                             (cand.account.name, cand.model.name, cand.quota_model, now)).fetchall()
        return max((r["until"] for r in rows), default=None)

    @_once_per_pass
    def held_reason(self, cand, now=None) -> str | None:
        """Why the candidate is held (429, auth, model_gone, ...): the reason of the longest active hold."""
        now = self.clock() if now is None else now
        with self._db() as c:
            r = c.execute("""SELECT reason FROM holds WHERE account=? AND model IN (?, ?, '') AND until > ?
                ORDER BY until DESC LIMIT 1""", (cand.account.name, cand.model.name, cand.quota_model, now)).fetchone()
        return r["reason"] if r else None

    def recent_calls(self, cand, now=None) -> list:
        now = self.clock() if now is None else now
        return [r["ts"] for r in self._rows(cand.account.name, cand.quota_model, now - 60)]

    def _busiest_minute(self, cand, now) -> int:
        """The most calls that were answered within one minute, in the PACE_PROOF_S before the last two minutes."""
        ts = [r["ts"] for r in self._rows(cand.account.name, cand.quota_model, now - PACE_PROOF_S) if r["ts"] < now - 120]
        best = i = 0
        for j, t in enumerate(ts):
            while ts[i] <= t - 60:
                i += 1
            best = max(best, j - i + 1)
        return best

    def failed(self, cand, retry_after=None, reason="429", now=None):
        """The service pushed back: cool down, and learn a safe pace below the one that failed. A model's server error
        or timeout teaches no pace: over 1,700 calls they were no more frequent when we called faster. Nor does that of a
        plain API with a stated rate per minute, only that of one whose pace is our guess."""
        now = self.clock() if now is None else now
        per_min = min((r.amount for r, _ in self._rules(cand) if r.unit == "requests" and r.mode == "rolling" and r.window_s == 60), default=0)
        ours = reason == "429" or cand.key.startswith("up:") and not per_min
        calls = self.recent_calls(cand, now) if ours else []
        if retry_after and len(calls) <= per_min / 2:
            calls, ours = [], False     # far below the known rate: another user of the key, not our pace; just wait as told
        whole = min((r.amount for r, scope in self._rules(cand) if scope is None and r.unit == "requests" and r.mode == "rolling"
                     and r.window_s == 60), default=0)
        if whole and ours and not cand.key.startswith("up:") and now - self._since >= 60 and len(self._starts(cand.account.name, None, now - 60)) <= 0.9 * whole:
            calls, ours = [], False     # the limit is for all models of the account, and we are below it: this model is busy
        if calls and self._busiest_minute(cand, now) >= 2 * len(calls):
            calls, ours = [], False     # twice this pace was fine a short while ago: the service is busy, not we too fast
        return self.pacer.failure(cand.key, calls, retry_after, reason, now, ours)

    def started(self, cand, now=None):
        """A call begins. The provider counts it now, not when its answer comes a minute later or never."""
        now = self.clock() if now is None else now
        begun = self._begun.setdefault(cand.account.name, deque(maxlen=1000))
        begun.append((now, cand.quota_model))
        self.pacer.started(cand.key, now)

    def succeeded(self, cand, now=None):
        self.pacer.success(cand.key, now)

    def last_observed(self, account: str) -> float:
        """Last time we learned something from the provider: a header reading or a probe."""
        with self._db() as c:
            r = c.execute("SELECT MAX(observed_at) m FROM obs WHERE account=?", (account,)).fetchone()
            p = c.execute("SELECT ts FROM probes WHERE account=?", (account,)).fetchone()
        return max(r["m"] or 0.0, p["ts"] if p else 0.0)

    def mark_probed(self, account: str, now=None):
        now = self.clock() if now is None else now
        with self._db() as c:
            c.execute("INSERT INTO probes VALUES (?,?) ON CONFLICT(account) DO UPDATE SET ts=excluded.ts", (account, now))

    # ---- rule evaluation -----------------------------------------------
    def _rules(self, cand):
        """(rule, model_scope) pairs; model_scope None = whole account."""
        amount, ts = self._stated.get((cand.account.name, cand.quota_model), (0, 0))
        stated = amount if self.clock() - ts < STATED_DAYS * 86400 else 0
        rs = [(replace(r, amount=stated) if stated and r.unit == "requests" and r.window_s == 86400 else r, cand.quota_model)
              for r in cand.model.rules] + [(r, None) for r in cand.account.rules]
        if not rs:
            from .registry import Rule
            rs = [(Rule.parse(self.reg.defaults.get("unknown_limit",
                  {"unit": "requests", "amount": 100, "per": "day", "mode": "rolling"})), cand.quota_model)]
        return rs

    def _rows(self, account, model, since):
        q = "SELECT ts, tokens, credits FROM usage WHERE account=? AND ts>=?"
        a = [account, since]
        if model is not None:
            q += " AND model=?"
            a.append(model)
        with self._db() as c:
            return c.execute(q + " ORDER BY ts", a).fetchall()

    def _starts(self, account, model, since) -> list:
        return [t for t, m in self._begun.get(account, ()) if t >= since and model in (None, m)]

    def _header_remaining(self, cand, rule, scope, now):
        """(remaining, reset time, refill rate) as reported by the provider, adjusted for use since, or None.

        Some providers (Groq) run a leaky bucket: the limit refills evenly and the reported reset is the time until it
        is *full*, not until the next call. The numbers show it: reset == used / limit * window. Such a reading gets a
        refill rate (units per second) and stays valid for a whole window."""
        if rule.mode == "interval" or rule.unit == "credits":
            return None
        with self._db() as c:
            o = c.execute("SELECT * FROM obs WHERE account=? AND model=?",
                          (cand.account.name, cand.quota_model)).fetchone()
        if not o:
            return None
        # headers describe one request window and one token window: the longest request
        # rule and the first token rule of the scope they were reported for
        group = [r for r, s in self._rules(cand) if r.unit == rule.unit and s == scope and r.mode != "interval"]
        if rule.unit == "requests":
            if rule is not max(group, key=lambda r: r.window_s):
                return None
            rem, reset = o["remaining_requests"], o["reset_requests_at"]
        else:
            if rule is not group[0]:
                return None
            rem, reset = o["remaining_tokens"], o["reset_tokens_at"]
        if reset is None:
            reset = o["observed_at"] + HEADER_TTL_S   # provider sent no reset time: do not trust it for long
        rate = rule.amount / rule.window_s
        full_in = reset - o["observed_at"]
        bucket = (rem is not None and rule.mode == "rolling" and rem < rule.amount
                  and abs(full_in - (rule.amount - rem) / rate) <= 0.01 * full_in + 1)
        if rem is None or now >= (o["observed_at"] + rule.window_s if bucket else reset):
            return None
        used_since = self._rows(cand.account.name, scope, o["observed_at"])
        spent = len([r for r in used_since if r["ts"] > o["observed_at"]]) if rule.unit == "requests" \
            else sum(r["tokens"] for r in used_since if r["ts"] > o["observed_at"])
        if bucket:
            rem = min(rule.amount, rem + (now - o["observed_at"]) * rate)
        return max(0.0, rem - spent), reset, rate if bucket else None

    @_once_per_pass
    def _state(self, cand, rule, scope, now) -> dict:
        """Used / remaining / next time capacity returns for one rule."""
        acct = cand.account.name
        if rule.mode == "interval":
            rows = self._rows(acct, scope, now - rule.window_s * 2)
            last = max((r["ts"] for r in rows), default=None)
            ready = last is None or now >= last + rule.window_s
            return {"amount": 1.0, "used": 0.0 if ready else 1.0, "remaining": 1.0 if ready else 0.0,
                    "next_refill": None if ready else last + rule.window_s, "last": last, "source": "counted",
                    "rows": []}
        if rule.mode == "fixed":
            start, nxt = fixed_bounds(rule, now)
        else:
            start, nxt = now - rule.window_s, None
        rows = self._rows(acct, scope, start)
        if rule.unit == "requests" and rule.mode == "rolling" and rule.window_s <= 60:      # answers count only from before a restart
            rows = [r for r in rows if r["ts"] < self._since] + [
                {"ts": t} for t in self._starts(acct, scope, start)]
        units = [1 if rule.unit == "requests" else r[rule.unit] for r in rows]
        used = float(sum(units))
        remaining = rule.amount - used
        source, refill, rate = "counted", nxt, None
        hr = self._header_remaining(cand, rule, scope, now)
        if hr is not None:   # a live provider reading is in play; the lower of it and our count wins
            source, rate = "header", hr[2]
            if rate:             # the provider's own bucket knows more than our count: also what others used the key for
                remaining = hr[0]
                refill = now + (1 - remaining % 1) / rate if remaining < rule.amount else None
            elif hr[0] < remaining:
                remaining, refill = hr[0], hr[1] if hr[1] else refill
        if rule.mode == "rolling" and refill is None and rows:
            refill = rows[0]["ts"] + rule.window_s
        return {"amount": rule.amount, "used": rule.amount - remaining, "remaining": remaining,
                "next_refill": refill, "source": source, "rows": list(zip((r["ts"] for r in rows), units)),
                "start": start, "next_reset": nxt, "rate": rate}

    def _free_at(self, rule, st, cap, now):
        """Earliest time `used` <= cap (i.e. enough room for the call), or None."""
        if rule.mode == "fixed":
            return st["next_reset"] if cap >= 0 else None
        if cap < 0:
            return None
        used = st["amount"] - st["remaining"]
        if st.get("rate"):
            return now + max(0.0, used - cap) / st["rate"]
        if rule.mode == "rolling" and st["source"] == "counted":
            for ts, u in st["rows"]:
                used -= u
                if used <= cap:
                    return ts + rule.window_s
        return st["next_refill"] or now + 60

    def reserve_share(self, rule) -> float:
        most = next((n for s, n in RESERVE_MAX.items() if rule.window_s >= s), None)
        return min(self.reserve, most / rule.amount) if most and rule.mode == "rolling" and rule.unit == "requests" else self.reserve

    def _reserved(self, rule, st, now) -> float:
        """What normal and idle work leaves for interactive calls. In a fixed window only for the time that is left: what is
        still unused at the reset is lost."""
        left = max(0.0, min(1.0, (st["next_reset"] - now) / rule.window_s)) if rule.mode == "fixed" else 1.0
        return self.reserve_share(rule) * rule.amount * left

    @_once_per_pass
    def _idle_threshold(self, cand, rule, scope, now) -> float:
        """The share idle work leaves free: the interactive reserve, a little spare, and IDLE_DEMAND of what other modes used in one
        window (measured over the last day at most). Never more than idle_pressure_threshold."""
        span = min(rule.window_s, 86400)
        with self._db() as c:
            used = c.execute(f"SELECT {'COUNT(*)' if rule.unit == 'requests' else f'SUM({rule.unit})'} FROM usage "
                             "WHERE account=? AND ts>? AND mode!='idle'" + (" AND model=?" if scope else ""),
                             (cand.account.name, now - span, *([scope] if scope else []))).fetchone()[0] or 0
        return round(min(self.threshold, self.reserve_share(rule) + IDLE_SPARE + IDLE_DEMAND * used * (rule.window_s / span) / rule.amount), 6)

    @_once_per_pass
    def _pace(self, cand, mode, now):
        return self.pacer.check(cand.key, mode, now)

    # ---- decisions -----------------------------------------------------
    def check(self, cand, tokens: int = 0, mode: str = "idle", now=None) -> Decision:
        now = self.clock() if now is None else now
        hold = self.held_until(cand, now)
        if hold:
            return Decision(False, hold, [
                f"on hold after {self.held_reason(cand, now) or 'an error'} until "
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(hold))}"])
        ok, until, why = self._pace(cand, mode, now)
        if not ok:
            return Decision(False, until, [why])
        waits, reasons, source, blocking = [], [], "counted", []
        impossible = False
        for rule, scope in self._rules(cand):
            st = self._state(cand, rule, scope, now)
            if st["source"] == "header":
                source = "header"
            if rule.mode == "interval":
                factor = 1.0 if mode == "interactive" else 1.0 / (1.0 - self.reserve)
                last = st["last"]
                if last is not None and now < last + rule.window_s * factor:
                    waits.append(last + rule.window_s * factor)
                    reasons.append(f"interval {rule.window_s:.0f}s not elapsed")
                continue
            need = 1.0 if rule.unit == "requests" else cand.credits(tokens) if rule.unit == "credits" else float(tokens)
            if rule.amount < need <= rule.amount * TOKEN_ESTIMATE_SLACK:
                need = rule.amount       # `tokens` is an estimate: let the provider decide a close call, on a full window
            floor = 0.0 if mode == "interactive" else self._reserved(rule, st, now)
            if mode != "interactive" and rule.unit == "tokens":
                floor = 0.0  # token buckets refill within a minute; no reserve needed
            if need > rule.amount:
                impossible = True
                reasons.append(f"one call of {need:.0f} tokens is over the limit of {rule.amount:.0f} tokens per {_per(rule)}")
                blocking.append(_blocking(rule, st, need, 0))
                continue
            if st["remaining"] - need < floor:
                # idle must also clear its own, higher threshold: do not promise the earlier time
                keep = max(need + floor, self._idle_threshold(cand, rule, scope, now) * rule.amount) if mode == "idle" and rule.mode == "rolling" else need + floor
                when = self._free_at(rule, st, rule.amount - keep, now)
                if rule.mode == "fixed" and floor and st["remaining"] >= need:      # the reserve shrinks before the reset
                    when = st["next_reset"] - (st["remaining"] - need) / (self.reserve * rule.amount) * rule.window_s
                    if mode == "idle":
                        when = max(when, st["next_reset"] - st["remaining"] / rule.amount / self._idle_threshold(cand, rule, scope, now) * rule.window_s)
                waits.append(when) if when else None
                reasons.append(f"{max(0, st['remaining']):.0f} of {rule.amount:.0f} {rule.unit} per {_per(rule)} left"
                               + (f", the last {floor:.0f} are reserved for interactive tasks" if floor else
                                  f", this call needs {need:.0f}" if rule.unit == "tokens" else ""))
                blocking.append(_blocking(rule, st, need, floor))
                continue
            if mode == "idle":
                frac = st["remaining"] / rule.amount
                full = thr = self._idle_threshold(cand, rule, scope, now)
                if rule.mode == "fixed":
                    thr *= max(0.0, (st["next_reset"] - now) / rule.window_s)
                if frac < thr:
                    # wait until the window has refilled / reset enough
                    when = self._free_at(rule, st, rule.amount - max(thr * rule.amount, need + floor), now)
                    if rule.mode == "fixed":            # the threshold shrinks towards the reset
                        when = st["next_reset"] - frac / full * rule.window_s
                    waits.append(when) if when else None
                    reasons.append(f"{st['remaining']:.0f} of {rule.amount:.0f} {rule.unit} per {_per(rule)} left; "
                                   f"idle tasks wait until {thr * rule.amount:.0f} are free")
                    blocking.append(_blocking(rule, st, need, thr * rule.amount))
        if impossible:
            return Decision(False, None, reasons, source, blocking)
        if reasons:
            return Decision(False, max(waits) if waits else None, reasons, source, blocking)
        return Decision(True, None, [], source)

    def snapshot(self, now=None) -> list:
        """Per candidate and rule: limit, used, remaining, source, next refill, reserve."""
        now = self.clock() if now is None else now
        out = []
        for cand in self.reg.candidates(self.env):
            rules = []
            for rule, scope in self._rules(cand):
                st = self._state(cand, rule, scope, now)
                rules.append({
                    "unit": rule.unit, "mode": rule.mode, "scope": "model" if scope else "account",
                    "limit": rule.amount, "used": round(st["used"], 2), "remaining": round(st["remaining"], 2),
                    "source": st["source"], "next_refill": st.get("next_refill"),
                    "next_reset": st.get("next_reset"),
                    "interactive_reserve": round(self._reserved(rule, st, now), 2) if rule.mode != "interval" else None,
                })
            out.append({"candidate": cand.key, "model": cand.model.name, "account": cand.account.name,
                        "tier": cand.model.tier, "held_until": self.held_until(cand, now),
                        "held_reason": self.held_reason(cand, now),
                        "pacing": self.pacer.state(cand.key, now), "rules": rules})
        return out


def _per(rule) -> str:
    return {60: "minute", 3600: "hour", 86400: "day", 30 * 86400: "month"}.get(int(rule.window_s), f"{rule.window_s:.0f} s")


def _blocking(rule, st, need, keep) -> dict:
    """`keep`: what must stay free after the call (interactive reserve, or the idle threshold)."""
    return {"unit": rule.unit, "per": _per(rule), "limit": rule.amount, "left": round(max(0.0, st["remaining"]), 1),
            "needed": need, "kept_free": round(keep, 1), "refills": "evenly" if st.get("rate") else
            {"fixed": "all at once at the reset time", "rolling": "as earlier calls leave the window"}.get(rule.mode),
            "source": st["source"]}


def _num(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None
