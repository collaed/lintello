"""Model performance ledger — learns how each model behaves as the input grows.

Every model call is recorded with its real input size. Sizes are bucketed in bands of 5% of the
model's declared context window (a 120k model resolves at 6k, a 45k one at 2.25k). From the
data we derive a *learned ceiling*: the input size where the success rate falls clearly below
the model's own baseline. The matcher prefers other models above that ceiling, so we find out
that "120k is fine until ~79k" or "45k is fine until ~42k" without trusting the declared number.

Outcome per run: ok | truncated (usable, but cut off at max_tokens) | invalid_output | empty | timeout | server | overflow.
overflow means the provider itself rejected the size: hard evidence that caps the ceiling directly.
Optional client feedback (score 0-1 per task) counts as a failure below 0.5.
Only the last WINDOW_DAYS count, so a model that improves gets another chance.
"""
import math
import os
import sqlite3
import statistics
import time
from contextlib import contextmanager

DB_PATH = os.environ.get("PERF_DB", "/data/perf.db")
WINDOW_DAYS = float(os.environ.get("INTELLO_PERF_DAYS", "30"))
BAND_FRACTION = 0.05
HEADROOM_DAYS = 7      # then the worker finds out again
MIN_TOTAL, MIN_BAND = 20, 5
DROP = 0.15            # a band is degraded when success < baseline - DROP
FLOOR = 0.5            # ...and never above this threshold floor
OVERFLOW_MARGIN = 0.95
HUNG_MIN_RUNS = 20
LAT_WINDOW_S, LAT_MIN_RUNS, LAT_RUNS = 6 * 3600, 5, 20   # recent latency: the latest 20 runs, none older than 6 hours
SIZE_SPAN, SIZE_PRIOR = 1.3, 3   # fitness for one input size: runs within this factor, plus this many at the overall share
RECENT = 100    # the latest runs that count for quality and fitness: a client's new check shows in hours, not after 30 days
JUDGED_MIN, JUDGED_PRIOR = 10, 5    # marks a model needs before they count for it, and the weight of the average
FAILURES = ("invalid_output", "empty", "timeout", "server", "overflow")


class Perf:
    def __init__(self, registry, db_path=None, clock=time.time):
        self.reg, self.db_path, self.clock = registry, db_path or DB_PATH, clock
        self._cache: dict = {}
        self._fit: dict = {}
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, model TEXT NOT NULL, task_id TEXT,
                kind TEXT, input_tokens INTEGER NOT NULL, output_tokens INTEGER, latency_s REAL,
                outcome TEXT NOT NULL, score REAL)""")
            c.execute("CREATE INDEX IF NOT EXISTS runs_model ON runs(model, ts)")
            c.execute("CREATE INDEX IF NOT EXISTS runs_kind ON runs(model, kind, ts)")
            c.execute("CREATE INDEX IF NOT EXISTS runs_task ON runs(task_id)")
            have = {x["name"] for x in c.execute("PRAGMA table_info(runs)")}
            for col, typ in (("chars", "INTEGER"), ("detail", "TEXT"), ("judged", "REAL")):
                if col not in have:
                    c.execute(f"ALTER TABLE runs ADD COLUMN {col} {typ}")
            c.execute("CREATE INDEX IF NOT EXISTS runs_scored ON runs(kind, ts, score) WHERE score IS NOT NULL")
            c.execute("CREATE INDEX IF NOT EXISTS runs_judged ON runs(kind, ts, model, judged) WHERE judged IS NOT NULL")
            c.execute("CREATE TABLE IF NOT EXISTS headroom (model TEXT PRIMARY KEY, tokens INTEGER NOT NULL, ts REAL NOT NULL)")

    @contextmanager
    def _db(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record(self, model: str, input_tokens: int, outcome: str, latency_s: float | None = None,
               output_tokens: int = 0, task_id: str | None = None, kind: str | None = None,
               chars: int | None = None, detail: str | None = None):
        with self._db() as c:
            c.execute("INSERT INTO runs (ts, model, task_id, kind, input_tokens, output_tokens, latency_s, outcome, chars, detail) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (self.clock(), model, task_id, kind, int(input_tokens), output_tokens, latency_s, outcome, chars, detail and str(detail)[:300]))
        self._forget(model, kind, good=outcome == "ok")

    def _forget(self, model, kind, good: bool):
        """Drop the kept figures that one run or score changes. After a good one, the ceiling and the fitness of a model with RECENT runs of
        the kind stay for their minute: it hardly moves them, and working them out for every answer kept the service at 100 % of a core."""
        if not good:
            self._cache.pop(model, None)
        for k in [k for k, v in self._fit.items() if k[:2] == (model, kind) and not (good and v[2])]:
            self._fit.pop(k, None)

    def learn_headroom(self, model: str, tokens: int):
        """This model spends max_tokens on hidden reasoning: remember the extra it needs, also after a restart."""
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO headroom VALUES (?,?,?)", (model, tokens, self.clock()))

    def headroom(self) -> dict:
        with self._db() as c:
            return {r["model"]: r["tokens"] for r in c.execute("SELECT * FROM headroom WHERE ts>?",
                                                               (self.clock() - HEADROOM_DAYS * 86400,))}

    def task_runs(self, task_id: str) -> list:
        """Every call made for one task, oldest first."""
        with self._db() as c:
            return [dict(r) for r in c.execute("""SELECT ts, model, kind, outcome, input_tokens, output_tokens, latency_s, score, judged, chars, detail
                FROM runs WHERE task_id=? ORDER BY id""", (task_id,))]

    def answered(self, since: float, kind: str | None, before: int | None) -> list:
        """The runs that gave an answer, newest first; `before` is a run id."""
        with self._db() as c:
            return c.execute("""SELECT id, ts, model, task_id, kind, score FROM runs WHERE ts>=? AND id<? AND (? IS NULL OR kind=?)
                AND task_id IS NOT NULL AND outcome IN ('ok','truncated') ORDER BY id DESC""",
                             (since, before or 1 << 62, kind, kind)).fetchall()

    def judge(self, task_id: str, mark: float) -> int:
        """The mark (0-1) of a strong model for the answer to this task (judge.py), kept apart from the client's score."""
        return self.feedback(task_id, mark, "judged")

    def marks(self, model: str, kind: str, days: float) -> int:
        with self._db() as c:
            return c.execute("SELECT COUNT(judged) FROM runs WHERE model=? AND kind=? AND ts>?", (model, kind, self.clock() - days * 86400)).fetchone()[0]

    def feedback(self, task_id: str, score: float, column: str = "score") -> int:
        with self._db() as c:
            # the answer came from the last good run; earlier ones (maybe another model's) did not earn the score
            hit = c.execute(f"UPDATE runs SET {column}=? WHERE id=(SELECT MAX(id) FROM runs WHERE task_id=? AND outcome IN ('ok','truncated')) "
                            "RETURNING model, kind", (float(score), task_id)).fetchall()
        for r in hit:
            self._forget(r["model"], r["kind"], good=column == "judged" or score >= 0.5)
            if column == "judged":                              # a mark moves the standing of every model of the kind
                for k in [k for k in self._fit if r["kind"] in k[:2]]:
                    self._fit.pop(k, None)
        return len(hit)

    def _rows(self, model):
        with self._db() as c:
            return c.execute("SELECT * FROM runs WHERE model=? AND ts>? ORDER BY input_tokens",
                             (model, self.clock() - WINDOW_DAYS * 86400)).fetchall()

    @staticmethod
    def _ok(r) -> bool:
        return r["outcome"] in ("ok", "truncated") and (r["score"] is None or r["score"] >= 0.5)

    def bands(self, model: str) -> list:
        m = self.reg.models.get(model)
        if not m:
            return []
        width = max(1, int(m.context_window * BAND_FRACTION))
        groups: dict = {}
        for r in self._rows(model):
            groups.setdefault(r["input_tokens"] // width, []).append(r)
        out = []
        for b in sorted(groups):
            rs = groups[b]
            lat = sorted(r["latency_s"] for r in rs if r["latency_s"] is not None)
            tps = [r["output_tokens"] / r["latency_s"] for r in rs
                   if r["latency_s"] and r["output_tokens"] and self._ok(r)]
            sc = [r["score"] for r in rs if r["score"] is not None]
            out.append({"from_tokens": b * width, "to_tokens": (b + 1) * width, "n": len(rs),
                        "success_rate": round(sum(self._ok(r) for r in rs) / len(rs), 3),
                        "p50_latency_s": round(lat[len(lat) // 2], 2) if lat else None,
                        "p95_latency_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else None,
                        "tokens_per_s": round(sum(tps) / len(tps), 1) if tps else None,
                        "avg_score": round(sum(sc) / len(sc), 2) if sc else None,
                        "failures": {o: sum(r["outcome"] == o for r in rs) for o in FAILURES
                                     if any(r["outcome"] == o for r in rs)}})
        return out

    def by_kind(self, model: str) -> dict:
        """Per task kind: runs, success rate, mean client score, and latency and size of the usable answers."""
        out: dict = {}
        for r in self._rows(model):
            k = out.setdefault(r["kind"] or "-", {"runs": 0, "ok": 0, "cut": 0, "empty": 0, "none": 0, "scores": [], "marks": [], "lat": [], "chars": []})
            k["runs"] += 1
            k["ok"] += self._ok(r)
            k["cut"] += r["outcome"] == "truncated"
            k["empty"] += r["outcome"] == "empty"
            k["none"] += r["outcome"] in ("server", "timeout")
            if r["score"] is not None:
                k["scores"].append(r["score"])
            if r["judged"] is not None:
                k["marks"].append(r["judged"])
            if r["outcome"] in ("ok", "truncated"):
                k["lat"] += [r["latency_s"]] if r["latency_s"] is not None else []
                k["chars"] += [r["chars"]] if r["chars"] is not None else []
        at = lambda xs, f: round(sorted(xs)[min(len(xs) - 1, int(f * len(xs)))], 2) if xs else None
        return {k: {"runs": v["runs"], "success_rate": round(v["ok"] / v["runs"], 3), "truncated": v["cut"], "empty": v["empty"], "no_answer": v["none"],
                    "avg_score": round(sum(v["scores"]) / len(v["scores"]), 2) if v["scores"] else None,
                    "scored_runs": len(v["scores"]),
                    **({"judged": {"mean": round(sum(v["marks"]) / len(v["marks"]), 2), "n": len(v["marks"])}} if v["marks"] else {}),
                    "p50_latency_s": at(v["lat"], 0.5), "p95_latency_s": at(v["lat"], 0.95),
                    "p50_answer_chars": at(v["chars"], 0.5)} for k, v in out.items()}

    def quality(self, model: str, kind: str, min_samples: int = 5) -> dict | None:
        """Mean of the latest RECENT client scores for one task kind with its sample count, or None below min_samples scored runs
        (a model with no evidence is admitted, so the ledger can learn)."""
        with self._db() as c:
            sc = [r[0] for r in c.execute("SELECT score FROM runs WHERE model=? AND kind=? AND ts>? AND score IS NOT NULL ORDER BY ts DESC LIMIT ?",
                                          (model, kind, self.clock() - WINDOW_DAYS * 86400, RECENT))]
        if len(sc) < min_samples:
            return None
        # margin: the standard error, how far the mean of so few scores may be off by chance
        return {"score": round(sum(sc) / len(sc), 3), "samples": len(sc),
                "margin": round(statistics.stdev(sc) / len(sc) ** 0.5, 3)}

    def _average(self, c, kind: str, since: float) -> float | None:
        """The mean client score of a kind over all models, for the models without enough scores of their own."""
        hit = self._fit.get(("average", kind))
        if not hit or self.clock() - hit[0] >= 60:
            hit = self._fit["average", kind] = (self.clock(), c.execute(
                "SELECT AVG(score) FROM runs WHERE kind=? AND ts>? AND score IS NOT NULL", (kind, since)).fetchone()[0])
        return hit[1]

    def _standing(self, c, model: str, kind: str, since: float) -> float:
        """How the judge's marks place this model among those marked for the kind: 1 = the best. A model with fewer
        than JUDGED_MIN marks counts as average."""
        hit = self._fit.get(("marks", kind))            # the same for every model of the kind
        if not hit or self.clock() - hit[0] >= 60:
            hit = self._fit["marks", kind] = (self.clock(), {r[0]: (r[1], r[2]) for r in c.execute(
                "SELECT model, COUNT(judged), SUM(judged) FROM runs WHERE kind=? AND ts>? AND judged IS NOT NULL GROUP BY model", (kind, since))})
        marks = hit[1]
        n = sum(k for k, _ in marks.values())
        if n < JUDGED_MIN:
            return 1.0
        mean = sum(s for _, s in marks.values()) / n
        enough = {m: x for m, x in marks.items() if x[0] >= JUDGED_MIN}     # one model's marks scatter by 0.28
        level = lambda m: (enough[m][1] + JUDGED_PRIOR * mean) / (enough[m][0] + JUDGED_PRIOR) if m in enough else mean
        best = max(map(level, [*enough, model]))
        return min(1.0, level(model) / best) if best else 1.0

    def fitness(self, model: str, kind: str, min_samples: int = 5, tokens: int | None = None) -> float | None:
        """One number for the choice of model, from its latest RECENT runs: share of usable answers x mean client score x standing by the judge's marks
        for this task kind, or None
        below min_samples answered runs. A model without enough scores counts at the kind's average score, so it is
        neither favoured nor penalised. A text cut off at max_tokens is usable only if the client scored it 0.5 or more. Provider outages (server, timeout) say nothing about quality and are left out.
        With `tokens` (the input size of a task) the share comes from runs of about that size, blended with SIZE_PRIOR runs
        at the overall share: a model can be fine on short inputs and hopeless on long ones."""
        step = round(4 * math.log2(tokens)) if tokens and tokens > 0 else None       # sizes 19% apart share one answer
        hit = self._fit.get((model, kind, step))
        if hit and self.clock() - hit[0] < 60:
            return hit[1]
        since = self.clock() - WINDOW_DAYS * 86400
        with self._db() as c:
            n, ok, scored, score = c.execute(
                "SELECT COUNT(*), SUM(outcome='ok' OR (outcome='truncated' AND COALESCE(score,0)>=0.5)), COUNT(score), AVG(score) FROM "
                "(SELECT outcome, score FROM runs WHERE model=? AND kind=? AND ts>? AND outcome IN ('ok','truncated','invalid_output','empty') "
                "ORDER BY ts DESC LIMIT ?)", (model, kind, since, RECENT)).fetchone()
            if n >= min_samples and scored < min_samples:
                score = self._average(c, kind, since)
            if n < min_samples:         # too little for this kind; but a model that never gave a usable answer to anything is a 0
                n, ok = c.execute("SELECT COUNT(*), SUM(outcome IN ('ok','truncated')) FROM runs WHERE model=? AND ts>? AND "
                                  "kind!='canary' AND outcome IN ('ok','truncated','invalid_output','empty')", (model, since)).fetchone()
                n = 0 if ok else n
            share = ok / n if n >= min_samples else None
            if share is None:           # nothing but timeouts for this kind in the last day: too slow for it
                late, answers = c.execute("SELECT COALESCE(SUM(outcome='timeout'),0), COALESCE(SUM(outcome!='timeout'),0) FROM runs "
                                          "WHERE model=? AND kind=? AND ts>?", (model, kind, self.clock() - 86400)).fetchone()
                share = 0.0 if late >= 3 and not answers else None
            standing = self._standing(c, model, kind, since) if share else 1.0
            if share and step is not None:
                size = 2 ** (step / 4)
                near, good = c.execute(
                    "SELECT COUNT(*), COALESCE(SUM(outcome='ok' OR (outcome='truncated' AND COALESCE(score,0)>=0.5)),0) FROM runs "
                    "WHERE model=? AND kind=? AND ts>? AND outcome IN ('ok','truncated','invalid_output','empty') "
                    "AND input_tokens BETWEEN ? AND ?", (model, kind, since, size / SIZE_SPAN, size * SIZE_SPAN)).fetchone()
                share = (good + SIZE_PRIOR * share) / (near + SIZE_PRIOR)
        val = None if share is None else share * (1.0 if score is None else score) * standing
        self._fit[(model, kind, step)] = (self.clock(), val, n >= RECENT)
        return val

    def ceiling(self, model: str) -> int | None:
        """Largest input (tokens) the model has handled reliably, or None when there is no evidence."""
        hit = self._cache.get(model)
        if hit and self.clock() - hit[0] < 60:
            return hit[1]
        val = self._compute(model)
        self._cache[model] = (self.clock(), val)
        return val

    def _compute(self, model):
        m = self.reg.models.get(model)
        width = max(1, int(m.context_window * BAND_FRACTION)) if m else 1
        with self._db() as c:           # counted by SQLite: a busy model has tens of thousands of runs (`bands` loads them all)
            rows = c.execute("SELECT input_tokens/?, COUNT(*), SUM(outcome IN ('ok','truncated') AND COALESCE(score,1)>=0.5), "
                             "MIN(CASE WHEN outcome='overflow' THEN input_tokens END) FROM runs WHERE model=? AND ts>? GROUP BY 1 ORDER BY 1",
                             (width, model, self.clock() - WINDOW_DAYS * 86400)).fetchall()
        caps = []
        overflow = [low for *_, low in rows if low is not None]
        if overflow:
            caps.append(int(min(overflow) * OVERFLOW_MARGIN))
        if sum(n for _, n, *_ in rows) >= MIN_TOTAL:
            solid = [{"from_tokens": b * width, "n": n, "success_rate": round(ok / n, 3)} for b, n, ok, _ in rows if n >= MIN_BAND]
            base = solid[:3]
            if base:
                n = sum(b["n"] for b in base)
                baseline = sum(b["success_rate"] * b["n"] for b in base) / n
                thr = max(FLOOR, baseline - DROP)
                for i, b in enumerate(solid[len(base):], start=len(base)):
                    nxt = solid[i + 1] if i + 1 < len(solid) else None
                    if b["success_rate"] < thr and (nxt is None or nxt["success_rate"] < thr):
                        caps.append(b["from_tokens"])
                        break
        caps = [c for c in caps if c > 0]
        return min(caps) if caps else None

    def latency(self, model: str) -> dict | None:
        """Recent latency of successful runs (p50/p90 seconds), or None below LAT_MIN_RUNS samples."""
        with self._db() as c:
            xs = sorted(r[0] for r in c.execute(
                "SELECT latency_s FROM runs WHERE model=? AND outcome IN ('ok','truncated') AND latency_s IS NOT NULL AND ts>? "
                "ORDER BY ts DESC, id DESC LIMIT ?", (model, self.clock() - LAT_WINDOW_S, LAT_RUNS)))
        if len(xs) < LAT_MIN_RUNS:
            return None
        q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
        return {"p50_s": round(q(0.5), 2), "p90_s": round(q(0.9), 2), "n": len(xs), "window_h": LAT_WINDOW_S // 3600}

    def hung_after(self, model: str, max_tokens: int, waiting: bool = False) -> float | None:
        """Seconds after which a call has most likely hung: ten times the recent p90, and twice what `max_tokens` take at
        the usual speed. A third of that when somebody is `waiting`: a second call then answers sooner than a slow first
        one. None without enough recent runs."""
        with self._db() as c:
            rs = c.execute("SELECT latency_s, output_tokens FROM runs WHERE model=? AND outcome IN ('ok','truncated') "
                           "AND latency_s IS NOT NULL AND ts>?", (model, self.clock() - LAT_WINDOW_S)).fetchall()
        if len(rs) < HUNG_MIN_RUNS:
            return None
        xs = sorted(r[0] for r in rs)
        per_token = sorted(r[0] / r[1] for r in rs if (r[1] or 0) >= 50)         # a one-word answer says nothing about speed
        if not per_token:
            return None
        t = per_token[len(per_token) // 2] * max_tokens
        p90 = xs[int(0.9 * len(xs))]
        return max(10.0, 3 * p90, t) if waiting else max(30.0, 10 * p90, 2 * t)

    def report(self, model: str) -> dict:
        m = self.reg.models[model]
        bands = self.bands(model)
        lat = [b for b in bands if b["p95_latency_s"] and b["n"] >= MIN_BAND]
        slow = None
        if len(lat) > 3:
            base = sum(b["p95_latency_s"] for b in lat[:3]) / 3
            slow = next((b["from_tokens"] for b in lat[3:] if b["p95_latency_s"] > 4 * base), None)
        c = self.ceiling(model)
        return {"model": model, "declared_context_window": m.context_window, "learned_ceiling": c,
                "effective_context": min(m.context_window, c) if c else m.context_window,
                "latency_degrades_from": slow, "recent_latency": self.latency(model), "runs_considered": sum(b["n"] for b in bands),
                "window_days": WINDOW_DAYS, "bands": bands, "by_kind": self.by_kind(model),
                "confidence": "none" if not bands else ("low" if sum(b["n"] for b in bands) < MIN_TOTAL else "ok")}
