"""Adaptive pacing: back off when a service says we asked too much, then come back gently.

Per candidate (account/model) we learn from failures (429, 5xx, timeouts):

  failure      measure the pace we were actually running (mean spacing of our recent calls),
               remember it as `fail_interval`, and set a safe ceiling `cap_interval = fail_interval / BETA`
               (i.e. at most 85 % of the rate that failed). Cool down first: at least the provider's
               retry-after, otherwise exponential back-off 30 s, 60 s, 120 s ... (capped, with jitter). When the
               first call after a retry-after fails too, the back-off is the minimum until a call succeeds.
  recovery     after the cooldown, restart at SLOW_START x the safe spacing (half speed), then each success
               shortens the spacing by STEP (about +5 % rate) until it reaches the safe ceiling. Never faster.
  failing again at the ramped pace sets a new, slower ceiling and doubles the cooldown.
  forgiving    after RELAX_S of clean running at the ceiling the ceiling relaxes by RELAX_F; once it would
               exceed the rate that originally failed, the memory is cleared (the trouble was transient).

  hung calls   after a pause for calls that got no answer, one call goes first and the others wait for its result: a hung
               call shows only after minutes, and until then every free slot would have gone to the same trouble

Cooldown blocks every mode (hammering a failing service helps nobody); the recovery spacing only applies
to normal and idle work, so an interactive call may still go through and test the water.
"""
import os
import random
import sqlite3
import time
from contextlib import contextmanager

BETA = 0.85            # stay at or below 85 % of the failing rate
SLOW_START = 2.0       # first calls after a cooldown run at half the safe rate
STEP = 0.95            # each success shortens the spacing by 5 %
BACKOFF_BASE_S, BACKOFF_MAX_S = 30.0, 3600.0
RATE_WINDOW_S = 60.0   # window used to measure the pace that failed
RELAX_S, RELAX_F = 900.0, 0.9
FIRST_CALL_S = 120.0   # after a pause for hung calls the others wait at most this long for the first one
STREAK_FORGIVES = 5    # this many successes in a row take one failure off the counter


class Pacer:
    _conn = None             # set by Gate.one_pass()

    def __init__(self, db_path: str, clock=time.time, rng=random.random):
        self.db_path, self.clock, self.rng = db_path, clock, rng
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS pacing (
                key TEXT PRIMARY KEY, fails INTEGER DEFAULT 0, streak INTEGER DEFAULT 0, cooldown_until REAL DEFAULT 0,
                fail_interval REAL, cap_interval REAL, interval REAL, last_call REAL DEFAULT 0, last_change REAL DEFAULT 0,
                reason TEXT, in_a_row INTEGER DEFAULT 0)""")
            if "in_a_row" not in {x["name"] for x in c.execute("PRAGMA table_info(pacing)")}:
                c.execute("ALTER TABLE pacing ADD COLUMN in_a_row INTEGER DEFAULT 0")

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

    def _get(self, c, key):
        return c.execute("SELECT * FROM pacing WHERE key=?", (key,)).fetchone()

    # ---- decisions ------------------------------------------------------
    def check(self, key: str, mode: str = "idle", now=None) -> tuple[bool, float | None, str]:
        """(allowed, earliest retry time, reason)."""
        now = self.clock() if now is None else now
        with self._db() as c:
            r = self._get(c, key)
            if not r:
                return True, None, ""
            if now < r["cooldown_until"]:
                return False, r["cooldown_until"], f"cooling down after {max(r['fails'], r['in_a_row'])} failure(s) ({r['reason']})"
            if (r["reason"] == "timeout" and r["fails"] and r["in_a_row"] and mode != "interactive"
                    and r["last_call"] >= r["cooldown_until"] and now < r["last_call"] + FIRST_CALL_S):
                return False, r["last_call"] + FIRST_CALL_S, "one call at a time after hung calls, until one is answered"
            if r["cap_interval"] is None:
                return True, None, ""
            self._relax(c, r, now)
            r = self._get(c, key)
            if r is None or r["cap_interval"] is None:
                return True, None, ""
            if mode != "interactive" and now < r["last_call"] + r["interval"]:
                return False, r["last_call"] + r["interval"], \
                    f"recovering: one call per {r['interval']:.1f}s (safe ceiling {r['cap_interval']:.1f}s)"
        return True, None, ""

    def state(self, key: str, now=None) -> dict:
        now = self.clock() if now is None else now
        with self._db() as c:
            r = self._get(c, key)
        if not r or (r["fails"] == 0 and r["cap_interval"] is None and not r["in_a_row"]):
            return {"state": "normal"}
        return {"state": "cooling" if now < r["cooldown_until"] else "recovering" if r["cap_interval"] else "normal",
                "failures": r["fails"], "failures_in_a_row": r["in_a_row"], "cooldown_until": r["cooldown_until"] or None,
                "current_interval_s": round(r["interval"], 2) if r["interval"] else None,
                "safe_interval_s": round(r["cap_interval"], 2) if r["cap_interval"] else None,
                "failed_at_interval_s": round(r["fail_interval"], 2) if r["fail_interval"] else None,
                "reason": r["reason"]}

    # ---- learning -------------------------------------------------------
    def failure(self, key: str, recent_calls: list, retry_after: float | None = None, reason: str = "429", now=None,
                pace: bool = True):
        """`recent_calls`: timestamps of our recent calls to this target (newest last). `pace`: our pace may be the cause;
        if not, a pace learned earlier stays as it is. Returns cooldown end."""
        now = self.clock() if now is None else now
        calls = [t for t in recent_calls if now - RATE_WINDOW_S < t <= now]
        # With fewer than two recent calls there is no evidence that our pace was the problem (an outage or an
        # exhausted quota looks the same): cool down and back off, but do not invent a speed limit.
        observed = max((calls[-1] - calls[0]) / (len(calls) - 1), 0.05) if len(calls) >= 2 else None
        with self._db() as c:
            r = self._get(c, key)
            if r and now < r["cooldown_until"] and not (reason == "429" and pace):     # was under way when the pause began: the same trouble
                return r["cooldown_until"]
            # one hung call or bad gateway: remember it, nothing more (after 40 of 40 lone 502s of a model all calls went well)
            if reason in ("timeout", "HTTP 502") and not (r and (r["fails"] or r["in_a_row"])):
                c.execute("INSERT INTO pacing (key, fails, streak, cooldown_until, last_call, last_change, reason, in_a_row) VALUES "
                          "(?,0,0,0,0,?,?,1) ON CONFLICT(key) DO UPDATE SET in_a_row=1, reason=excluded.reason", (key, now, reason))
                return now
            busy = reason == "429" and not pace         # costs nothing: not one of the failures that make a later pause longer
            fails = (r["fails"] if r else 0) + (0 if busy else 1)
            # the pace that just failed: what we measured, or the ramped pace we were holding, whichever was slower
            # (refused again at the first call after a pause: the block still stands, which says nothing about our pace)
            held = r["interval"] if pace and r and r["cap_interval"] and now >= r["cooldown_until"] and not r["in_a_row"] else 0
            failed_at = max(observed or 0, held or 0) or None
            prev_cap = r["cap_interval"] if r and r["cap_interval"] else None
            cap = min(max(failed_at / BETA if failed_at else 0, prev_cap or 0), BACKOFF_MAX_S / SLOW_START) or None
            in_a_row = (r["in_a_row"] if r else 0) + 1
            back = lambda n: min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** min(n - 1, 20)) * (1 + 0.1 * self.rng())
            if retry_after:             # trusted once; if the first call after it fails too, it was wrong ("retry in 1 s", for hours)
                cool = max(retry_after, back(in_a_row - 1) if in_a_row > 1 else 0)
            else:
                # a busy service that refuses now and then answers in between: only refusals in a row make the pause longer.
                # Other failures cost a slot and time, so all of them count
                cool = back(in_a_row if busy else max(fails, in_a_row))
            until = now + cool
            c.execute("""INSERT INTO pacing (key, fails, streak, cooldown_until, fail_interval, cap_interval, interval,
                last_call, last_change, reason, in_a_row) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET fails=excluded.fails, streak=0, cooldown_until=excluded.cooldown_until,
                fail_interval=excluded.fail_interval, cap_interval=excluded.cap_interval, interval=excluded.interval,
                last_call=excluded.last_call, last_change=excluded.last_change, reason=excluded.reason,
                in_a_row=excluded.in_a_row""",
                      (key, fails, 0, until, failed_at or (r["fail_interval"] if r else None), cap, cap * SLOW_START if cap else None, 0,
                       until if pace or not prev_cap else r["last_change"], reason, in_a_row))     # only our pace restarts RELAX_S
        return until

    def started(self, key: str, now=None):
        """A call begins: the learned spacing counts from here. (From the answer, a slot that it frees could never go to the
        same model, and a model that answers often would hardly start.)"""
        with self._db() as c:
            c.execute("UPDATE pacing SET last_call=? WHERE key=?", (self.clock() if now is None else now, key))

    def success(self, key: str, now=None):
        now = self.clock() if now is None else now
        with self._db() as c:
            r = self._get(c, key)
            if not r:
                return
            streak, fails = r["streak"] + 1, r["fails"]
            if streak >= STREAK_FORGIVES and fails > 0:
                fails, streak = fails - 1, 0
            interval = r["interval"]
            if r["cap_interval"] and now >= r["cooldown_until"]:
                interval = max(r["cap_interval"], interval * STEP)   # speed up gently, never past the ceiling
            # an answer that arrives in a pause for hung calls belongs to an older call: the first call after it still decides
            hung = r["reason"] == "timeout" and now < r["cooldown_until"]
            c.execute("UPDATE pacing SET fails=?, streak=?, interval=?, in_a_row=? WHERE key=?",
                      (fails, streak, interval, r["in_a_row"] if hung else 0, key))

    def _relax(self, c, r, now):
        """Clean running at the ceiling for RELAX_S lets the ceiling creep back up; past the old failing rate, forget."""
        if r["interval"] > r["cap_interval"] * 1.0001 or now - r["last_change"] < RELAX_S:
            return
        cap = r["cap_interval"] * RELAX_F
        if r["fail_interval"] is None or cap <= r["fail_interval"] * RELAX_F:
            c.execute("DELETE FROM pacing WHERE key=?", (r["key"],))
        else:
            c.execute("UPDATE pacing SET cap_interval=?, interval=?, last_change=? WHERE key=?",
                      (cap, cap, now, r["key"]))
