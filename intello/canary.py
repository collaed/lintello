"""Canaries: a daily check of every model with a synthetic question that has one right answer.

A retired or misbehaving model is found on idle budget instead of on a client's task. A model that fails twice in a
row, or that the provider says is gone or has no free quota, is blocked from matching until a canary passes; so is a
model marked "probation": true in the registry until its first pass. State is kept per candidate (model on one
account), because a provider may retire a model for one key only. The text never contains client input.
"""
import os

EVERY_S = float(os.environ.get("INTELLO_CANARY_HOURS", "24")) * 3600    # 0 = off
FAILS_TO_BLOCK = 2           # one odd answer is not proof
RETRY_S, BLOCKED_RETRY_S = 3600, 6 * 3600

PROMPT = ('A box holds 17 red marbles and 25 blue marbles. Reply with a JSON object with two keys: "total" (the number '
          'of marbles, an integer) and "most" (the colour of which there are more, a lower-case word).')
EXPECTED = {"total": 42, "most": "blue"}
OUTPUT = {"format": "json", "schema": None, "max_tokens": 1024}   # room for models that think before answering
TOKENS = 1200                # budget check before the call


class Canary:
    def __init__(self, gate, every_s: float = EVERY_S):
        self.gate, self.every_s = gate, every_s
        with gate._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS canaries (key TEXT PRIMARY KEY, ts REAL NOT NULL, ok INTEGER NOT NULL,
                fails INTEGER NOT NULL, blocked INTEGER NOT NULL, detail TEXT)""")
            self._st = {r["key"]: dict(r) for r in c.execute("SELECT * FROM canaries")}

    def record(self, cand, ok: bool, detail: str = "", definitive: bool = False, now=None):
        """definitive: the provider itself said the model cannot be used, so one result is enough to block it."""
        now = self.gate.clock() if now is None else now
        fails = 0 if ok else self._st.get(cand.key, {}).get("fails", 0) + 1
        st = {"key": cand.key, "ts": now, "ok": int(ok), "fails": fails,
              "blocked": int(definitive or fails >= FAILS_TO_BLOCK), "detail": detail[:200]}
        with self.gate._db() as c:
            c.execute("INSERT OR REPLACE INTO canaries VALUES (:key,:ts,:ok,:fails,:blocked,:detail)", st)
        self._st[cand.key] = st

    def blocked(self, cand) -> str | None:
        """Why the matcher must not use this candidate, or None. Nothing is blocked when canaries are off."""
        if self.every_s <= 0 or cand.model.kind != "llm":
            return None
        st = self._st.get(cand.key)
        if st and st["blocked"]:
            return "canary_failed"
        return "probation" if cand.model.probation and not (st and st["ok"]) else None

    def state(self, cand) -> dict | None:
        st = self._st.get(cand.key)
        return st and {"ok": bool(st["ok"]), "at": st["ts"], "failures": st["fails"], "blocked": bool(st["blocked"]),
                       "detail": st["detail"]}

    def due(self, cands, now) -> list:
        """Candidates to check now, the longest unchecked first. A blocked model may use the normal budget."""
        if self.every_s <= 0:
            return []
        out = []
        for c in cands:
            if c.model.kind != "llm" or c.model.paid:
                continue
            st = self._st.get(c.key)
            wait = 0 if not st else self.every_s if st["ok"] else BLOCKED_RETRY_S if st["blocked"] else RETRY_S
            if (not st or now - st["ts"] >= wait) and self.gate.check(
                    c, TOKENS, "normal" if self.blocked(c) else "idle", now).allowed:
                out.append(c)
        return sorted(out, key=lambda c: self._st.get(c.key, {}).get("ts", 0))
