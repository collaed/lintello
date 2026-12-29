"""Background task queue — storage, validation and matching (SQLite).

Clients submit deadline-free work; the worker (taskworker.py) runs it on idle
capacity chosen by `next_for`. All state is persistent: a restart loses nothing.
"""
import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from . import canary, capacity, netsafe
from .quota import UNUSABLE
from .registry import TIERS

DB_PATH = os.environ.get("TASKS_DB", "/data/tasks.db")
MAX_INPUT_CHARS = int(os.environ.get("INTELLO_TASK_MAX_INPUT", "200000"))
MAX_IMAGES, MAX_IMAGE_CHARS = 4, 2_000_000     # per task; characters of one data URL (about 1.5 MB of image)
IMAGE_TOKENS = 1500      # what one image counts for in context_tokens: 180 to 1,850 were measured, depending on the model
IMAGE_URL = re.compile(r"data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/]+={0,2}")
RESULT_INLINE_MAX = int(os.environ.get("INTELLO_RESULT_INLINE_MAX", "65536"))
RETENTION_S = float(os.environ.get("INTELLO_RESULT_RETENTION_DAYS", "14")) * 86400
FINAL = ("done", "failed", "expired", "cancelled")
EVENT_NAMES = ("queued", "running", "done", "failed", "expired", "cancelled")
BACKOFF_S = (30, 120, 600, 3600, 21600)  # callback retries
PROMOTE_FRACTION = 0.10   # an idle task in the last 10 % of its lifetime is treated as normal
OWN_CLIENT, OWN_WEIGHT = "custodian", 0.05     # Lintello's own marks, exams and advice: about 2 % of a busy client's calls
STARVATION_S = float(os.environ.get("INTELLO_NORMAL_GUARANTEE_S", "600"))  # one normal call per N s per model
SLOT_FACTOR = 1.5        # models that share an account's slots: one that is this much faster (and as good) takes the slot
SOON_S = 2.5             # ... and the last free slot waits this long for it, when it is only between two paced calls
SLOW_FACTOR, SLOW_GAP_S, SLOW_GRACE_S = 3.0, 2.0, 20.0   # interactive: skip a model >3x slower (and >2 s slower) than a free alternative, for at most 20 s
SLOW_GAP_NORMAL_S = 30.0  # normal: the same, but only for a gain of more than half a minute
TASK_FIELDS = {"kind", "key", "prompt", "input", "needs", "min_tier", "context_tokens", "priority", "mode", "not_before",
               "expires_at", "max_attempts", "max_cost_usd", "output", "callback", "metadata", "system", "temperature",
               "providers", "exclude_providers", "models", "exclude_models", "data", "group", "affinity", "affinity_wait_s", "min_quality",
               "cache", "replace", "upstream", "request", "judge"}
JUDGED_ANSWER_S = 7 * 86400     # how long a marked answer can be read next to its mark (judge.py)
SAME_FACTS_S = 10      # tasks read one after the other share what is known about the models for this long
WAITING_AFTER_S = 60   # a task queued this long says why in its own view ("waiting")
UNTESTED = 0.5           # fitness assumed for a model without enough runs, except for the tasks that explore
PIN_GAP = 0.2            # a model does not become a group's model while one this much better is available
PIN_CALLS = 20           # calls a model should have left in the next hour to take on a whole group
BUSY_GRACE_S = 180.0     # how long a task leaves a model that mostly fails for a good one that is busy
PROVEN_WAIT_S = {"idle": 3600.0, "normal": 600.0}     # how long a task that two models failed waits for one with good results
QUALITY_GAP = 0.1        # a model steps aside for one that is this much better for the task kind (doubled per tier up)
RESULT_CACHE_S = 86400   # how long a client's own model answer can be served again ("cache" on a task)


def iso(ts):
    return None if ts is None else datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)  # conservative: ~3 chars per token


def explores(task_id: str) -> bool:
    """One task in five (fixed by its id) may try a model that is not proven for its kind although a proven one is free."""
    return int(task_id[-4:], 16) % 5 == 0


class TaskError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra):
        super().__init__(message)
        self.status, self.body = status, {"error": {"code": code, "message": message, **extra}}


class TaskStore:
    def __init__(self, registry, gate, db_path=None, clock=time.time, env=os.environ, resolver=None):
        self.reg, self.gate, self.clock, self.env = registry, gate, clock, env
        self.db_path = db_path or DB_PATH
        self._resolver = resolver  # test hook for netsafe
        self.perf = None           # optional Perf: learned per-model context ceilings
        self.canary = canary.Canary(gate)   # daily check per model; blocks the ones that fail
        self.slot_free = lambda cand, idle=False: True   # the worker tells which accounts have a call slot open
        self._guarantee: dict = {}  # candidate key -> last starvation-guard use
        self._facts: tuple[float, dict] = (0.0, {})   # waiting(): when, and what the gate said then
        self._init()

    # ---- storage -------------------------------------------------------
    @contextmanager
    def _db(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init(self):
        with self._db() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS clients (
                client_id TEXT PRIMARY KEY, name TEXT NOT NULL, key_hash TEXT NOT NULL UNIQUE,
                callback_secret TEXT NOT NULL, weight REAL DEFAULT 1, daily_cap INTEGER,
                disabled INTEGER DEFAULT 0, created_at REAL);
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY, client_id TEXT NOT NULL, kind TEXT NOT NULL, key TEXT,
                status TEXT NOT NULL, priority INTEGER, mode TEXT, prompt TEXT, input_text TEXT, input_ref TEXT,
                needs TEXT, min_tier TEXT, context_tokens INTEGER, max_cost_usd REAL, max_attempts INTEGER,
                output TEXT, callback TEXT, metadata TEXT, payload_hash TEXT,
                not_before REAL, expires_at REAL, retry_at REAL DEFAULT 0, attempts INTEGER DEFAULT 0,
                min_context INTEGER DEFAULT 0, excluded_models TEXT DEFAULT '[]',
                queued_at REAL, started_at REAL, finished_at REAL, model_used TEXT,
                result TEXT, usage TEXT, error TEXT, acked INTEGER DEFAULT 0);
            CREATE UNIQUE INDEX IF NOT EXISTS tasks_idem ON tasks(client_id, kind, key) WHERE key IS NOT NULL;
            CREATE INDEX IF NOT EXISTS tasks_status ON tasks(status, priority);
            CREATE INDEX IF NOT EXISTS tasks_started ON tasks(started_at);
            CREATE INDEX IF NOT EXISTS tasks_finished ON tasks(finished_at, client_id, status);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, client_id TEXT NOT NULL, task_id TEXT NOT NULL,
                type TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS events_client ON events(client_id, seq);
            CREATE INDEX IF NOT EXISTS events_task ON events(task_id);
            CREATE TABLE IF NOT EXISTS deliveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT, client_id TEXT, task_id TEXT, event_seq INTEGER,
                url TEXT, body TEXT, event TEXT, tries INTEGER DEFAULT 0, due_at REAL, status TEXT DEFAULT 'pending',
                last_status TEXT, delivery_id TEXT);
            CREATE INDEX IF NOT EXISTS deliveries_due ON deliveries(status, due_at);
            CREATE TABLE IF NOT EXISTS task_images (task_id TEXT PRIMARY KEY, urls TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS groups (
                client_id TEXT NOT NULL, grp TEXT NOT NULL, model TEXT NOT NULL, pinned_at REAL,
                PRIMARY KEY (client_id, grp));
            CREATE TABLE IF NOT EXISTS rejections (
                day TEXT NOT NULL, constraint_ TEXT NOT NULL, n INTEGER DEFAULT 0, PRIMARY KEY (day, constraint_));
            CREATE TABLE IF NOT EXISTS http_cache (
                client_id TEXT NOT NULL, h TEXT NOT NULL, result TEXT NOT NULL, stored_at REAL, expires_at REAL,
                PRIMARY KEY (client_id, h));
            CREATE TABLE IF NOT EXISTS slot_stats (
                candidate TEXT NOT NULL, day TEXT NOT NULL, used INTEGER DEFAULT 0, wasted_samples INTEGER DEFAULT 0,
                PRIMARY KEY (candidate, day));
            """)
            self._add_columns(c, "clients", {"policy": "TEXT", "idle_per_day": "INTEGER"})
            c.execute("UPDATE clients SET weight=? WHERE client_id=? AND weight=1", (OWN_WEIGHT, "cl_" + OWN_CLIENT))
            self._add_columns(c, "groups", {"moved": "TEXT"})
            self._add_columns(c, "tasks", {
                "filters": "TEXT", "grp": "TEXT", "affinity": "TEXT DEFAULT 'none'", "affinity_wait_s": "REAL",
                "affinity_met": "INTEGER", "min_quality": "REAL", "system": "TEXT", "temperature": "REAL",
                "cache_key": "TEXT", "cache_keep": "INTEGER DEFAULT 0", "judge": "TEXT"})
            c.execute("DROP INDEX IF EXISTS tasks_queue")           # replaced by tasks_waiting, which also has the filters
            c.execute("""CREATE INDEX IF NOT EXISTS tasks_waiting ON tasks(client_id, needs, min_tier, mode, filters, priority DESC, queued_at)
                WHERE status='queued'""")
            c.execute("CREATE INDEX IF NOT EXISTS tasks_pinned ON tasks(queued_at) WHERE status='queued' AND affinity='require'")
            self._add_columns(c, "http_cache", {"model": "TEXT", "keep": "INTEGER DEFAULT 0"})
            pins = c.execute("SELECT * FROM groups").fetchall()
            self._pins = {(r["client_id"], r["grp"]): r["model"] for r in pins}
            self._moves = {(r["client_id"], r["grp"]): json.loads(r["moved"]) for r in pins if r["moved"]}

    @staticmethod
    def _add_columns(c, table, cols):
        have = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
        for name, decl in cols.items():
            if name not in have:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    # ---- clients -------------------------------------------------------
    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def create_client(self, name: str, weight: float = 1.0, daily_cap: int | None = None,
                      policy: dict | None = None) -> dict:
        cid, key, secret = "cl_" + uuid.uuid4().hex[:12], "ik_" + secrets.token_urlsafe(24), "whsec_" + secrets.token_urlsafe(24)
        pol = self._parse_filters(policy, "policy")
        with self._db() as c:
            c.execute("""INSERT INTO clients (client_id, name, key_hash, callback_secret, weight, daily_cap, disabled,
                created_at, policy) VALUES (?,?,?,?,?,?,0,?,?)""",
                      (cid, name, self._hash(key), secret, weight, daily_cap, self.clock(), json.dumps(pol)))
        return {"client_id": cid, "name": name, "api_key": key, "callback_secret": secret,
                "weight": weight, "daily_cap": daily_cap, "policy": pol}  # shown once; only the key hash is stored

    def set_policy(self, client_id: str, policy: dict | None) -> dict | None:
        """Per-client default for providers / exclude_providers / models / data. Tasks may narrow it, never widen it."""
        pol = self._parse_filters(policy, "policy")
        with self._db() as c:
            n = c.execute("UPDATE clients SET policy=? WHERE client_id=?", (json.dumps(pol), client_id)).rowcount
        return pol if n else None

    def set_limits(self, client_id: str, body: dict) -> dict:
        """A client's own ceilings: {"idle_per_day": n}, model tasks in `idle` mode started per 24 hours; null = none."""
        n = body.get("idle_per_day") if isinstance(body, dict) and set(body) == {"idle_per_day"} else -1
        if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n < 0):
            raise TaskError(422, "invalid_task", 'send {"idle_per_day": <whole number of 0 or more, or null>}')
        with self._db() as c:
            c.execute("UPDATE clients SET idle_per_day=? WHERE client_id=?", (n, client_id))
        return {"idle_per_day": n}

    def _idle_left(self, c, now) -> dict:
        """client -> idle model tasks it may still start under its own ceiling, for the clients that set one."""
        return {r["client_id"]: max(0, r["idle_per_day"] - c.execute("""SELECT COUNT(*) FROM tasks WHERE client_id=? AND started_at>?
                AND mode='idle' AND needs NOT LIKE '["upstream:%'""", (r["client_id"], now - 86400)).fetchone()[0])
                for r in c.execute("SELECT client_id, idle_per_day FROM clients WHERE idle_per_day IS NOT NULL").fetchall()}

    def client_policy(self, client: dict) -> dict:
        # validated when it was set; a model that has since left the registry must not make every submit fail
        return json.loads(client["policy"]) if client.get("policy") else self._parse_filters(None, "policy")

    # ---- provider / model / data filters (issue #4) --------------------
    def _parse_filters(self, d, where: str) -> dict:
        if d is None:
            d = {}
        if not isinstance(d, dict):
            raise TaskError(422, "invalid_task", f"{where} must be an object")

        def lst(key, known):
            v = d.get(key)
            if v is None:
                return None
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise TaskError(422, "invalid_task", f"{where}.{key} must be a list of strings")
            bad = [x for x in v if x not in known]
            if bad:
                raise TaskError(422, "invalid_task", f"{where}.{key}: unknown {bad}; known: {sorted(known)}")
            return list(dict.fromkeys(v))
        data = d.get("data")
        if data not in (None, "any", "no_training"):
            raise TaskError(422, "invalid_task", f"{where}.data must be 'any' or 'no_training'")
        return {"providers": lst("providers", set(self.reg.providers)),
                "exclude_providers": lst("exclude_providers", set(self.reg.providers)) or [],
                "models": lst("models", set(self.reg.models)), "data": data,
                **({"exclude_models": x} if (x := lst("exclude_models", set(self.reg.models))) else {})}

    @staticmethod
    def _narrow(base: dict, task: dict) -> dict:
        """Effective filters: a task may only narrow what the client policy allows."""
        def inter(a, b):
            return b if a is None else a if b is None else [x for x in a if x in b]
        return {"providers": inter(base["providers"], task["providers"]),
                "exclude_providers": sorted(set(base["exclude_providers"]) | set(task["exclude_providers"])),
                "models": inter(base["models"], task["models"]),
                "data": "no_training" if "no_training" in (base["data"], task["data"]) else "any",
                **({"exclude_models": out} if (out := sorted({*base.get("exclude_models", ()), *task.get("exclude_models", ())})) else {})}

    def _filters(self, r) -> dict:
        return json.loads(r["filters"]) if r["filters"] else {}

    def _reject(self, constraint: str):
        day = time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
        with self._db() as c:
            c.execute("""INSERT INTO rejections (day, constraint_, n) VALUES (?,?,1)
                ON CONFLICT(day, constraint_) DO UPDATE SET n=n+1""", (day, constraint))

    def _pin(self, r) -> str | None:
        return self._pins.get((r["client_id"], r["grp"])) if r["grp"] else None

    def _pin_unavailable(self, pin: str, now: float) -> bool:
        cands = [c for c in self._cands() if c.model.name == pin]
        return not cands or all(self.gate.held_reason(c, now) in UNUSABLE or (self.canary and self.canary.blocked(c))
                                for c in cands)

    def _resolve_capable(self, client: dict, t: dict, cands: list):
        """Capable candidates after capability and filters; raises the 422 that names the constraint that failed."""
        capable = self.reg.capable(t["needs"], t["min_tier"], t["context_tokens"], t["max_cost_usd"],
                                   t["output"]["max_tokens"], cands=cands)
        up = next((n[len("upstream:"):] for n in t["needs"] if n.startswith("upstream:")), None)
        if not capable and up in self.reg.missing_keys(self.env):
            var = self.reg.missing_keys(self.env)[up]
            raise TaskError(422, "no_capable_model", f"upstream {up} has no key on this service",
                            failed_constraint="key", reason="missing_key", closest_model=None,
                            detail=f"the operator must set {' or '.join(var)}")
        if not capable:
            raise TaskError(422, "no_capable_model", "no configured model can ever satisfy this task",
                            **self.reg.why_none(t["needs"], t["min_tier"], t["context_tokens"], t["max_cost_usd"], cands))
        f = t["filters"]
        left = [c for c in capable if self.reg.filter_reason(f, c) is None]
        if not left:
            why = self.reg.filter_why(f, capable)
            self._reject(why["failed_constraint"])
            raise TaskError(422, "no_capable_model", "the provider/model/data filters leave no capable model",
                            **why, filters=f, removed=self._removed_list(capable, f))
        pin = self._pins.get((client["client_id"], t["group"])) if t["group"] else None
        if t["affinity"] == "require" and pin and pin not in {c.model.name for c in left}:
            self._reject("affinity")
            raise TaskError(422, "no_capable_model", f"group is pinned to {pin}, which cannot serve this task",
                            failed_constraint="affinity", reason="pinned_model_cannot_serve", closest_model=pin,
                            detail=f"affinity: require with group pinned to {pin}")
        return capable, left

    def _removed_list(self, capable, f) -> list:
        return [{"candidate": c.key, "provider": c.model.provider, "reason": self.reg.filter_reason(f, c)}
                for c in capable if self.reg.filter_reason(f, c)]

    # ---- groups (affinity) ---------------------------------------------
    def pin_group(self, client_id: str, grp: str, model: str, force: bool = True) -> str:
        if model not in self.reg.models:
            raise TaskError(422, "invalid_task", f"unknown model {model!r}")
        with self._db() as c:
            self._set_pin(c, client_id, grp, model, force)
        return self._pins[(client_id, grp)]

    def _set_pin(self, c, client_id, grp, model, force=False, why=None):
        """`why`: the service moves the group (a client's own choice is not a move)."""
        k = (client_id, grp)
        if force or k not in self._pins:
            moved = {"from": self._pins[k], "at": iso(self.clock()), "reason": why} if why else None
            c.execute("""INSERT INTO groups (client_id, grp, model, pinned_at, moved) VALUES (?,?,?,?,?)
                ON CONFLICT(client_id, grp) DO UPDATE SET model=excluded.model, pinned_at=excluded.pinned_at, moved=excluded.moved""",
                      (client_id, grp, model, self.clock(), json.dumps(moved) if moved else None))
            self._pins[k] = model
            self._moves.pop(k, None)
            if moved:
                self._moves[k] = moved

    def unpin_group(self, client_id: str, grp: str) -> bool:
        with self._db() as c:
            n = c.execute("DELETE FROM groups WHERE client_id=? AND grp=?", (client_id, grp)).rowcount
        self._pins.pop((client_id, grp), None)
        return bool(n)

    def group_info(self, client_id: str, grp: str) -> dict:
        with self._db() as c:
            st = c.execute("SELECT status, COUNT(*) n FROM tasks WHERE client_id=? AND grp=? GROUP BY status",
                           (client_id, grp)).fetchall()
            used = c.execute("""SELECT model_used, COUNT(*) n FROM tasks WHERE client_id=? AND grp=? AND status='done'
                GROUP BY model_used""", (client_id, grp)).fetchall()
        pin = self._pins.get((client_id, grp))
        return {"group": grp, "pinned_model": pin,
                "pinned_model_available": None if not pin else not self._pin_unavailable(pin, self.clock()),
                "moved": self._moves.get((client_id, grp)) if pin else None,
                "tasks": {r["status"]: r["n"] for r in st}, "models_used": {r["model_used"]: r["n"] for r in used}}

    def rotate(self, client_id: str, what: str) -> dict | None:
        new = ("ik_" if what == "key" else "whsec_") + secrets.token_urlsafe(24)
        with self._db() as c:
            cur = c.execute(f"UPDATE clients SET {'key_hash' if what == 'key' else 'callback_secret'}=? WHERE client_id=?",
                            (self._hash(new) if what == "key" else new, client_id))
        return {"client_id": client_id, "api_key" if what == "key" else "callback_secret": new} if cur.rowcount else None

    def ensure_client(self, name: str) -> dict:
        """Trust mode: identify a client by name and register it on first use (no key)."""
        name = "".join(ch for ch in (name or "default") if ch.isalnum() or ch in "-_.")[:64] or "default"
        cid = "cl_" + name
        with self._db() as c:
            r = c.execute("SELECT * FROM clients WHERE client_id=?", (cid,)).fetchone()
            if not r:
                c.execute("""INSERT INTO clients (client_id, name, key_hash, callback_secret, weight, daily_cap, disabled,
                    created_at) VALUES (?,?,?,?,?,NULL,0,?)""",
                          (cid, name, secrets.token_hex(32), "whsec_" + secrets.token_urlsafe(24),
                           OWN_WEIGHT if name == OWN_CLIENT else 1, self.clock()))
                r = c.execute("SELECT * FROM clients WHERE client_id=?", (cid,)).fetchone()
        return dict(r)

    def auth(self, key: str) -> dict | None:
        if not key:
            return None
        with self._db() as c:
            r = c.execute("SELECT * FROM clients WHERE key_hash=? AND disabled=0", (self._hash(key),)).fetchone()
        return dict(r) if r else None

    def client_secret(self, client_id: str) -> str:
        with self._db() as c:
            r = c.execute("SELECT callback_secret FROM clients WHERE client_id=?", (client_id,)).fetchone()
        return r["callback_secret"] if r else ""

    # ---- submit --------------------------------------------------------
    def _http_task(self, body: dict) -> dict:
        """Task against an upstream API: {"upstream": "google-books", "request": {"method", "path", "query", "body"}}."""
        name, req = body["upstream"], body.get("request") or {}
        up = self.reg.upstreams.get(name)
        if not up:
            raise TaskError(422, "unknown_upstream", f"unknown upstream {name!r}", known=sorted(self.reg.upstreams))
        method, path = str(req.get("method", "GET")).upper(), str(req.get("path", ""))
        prefix = up.get("path_prefix", "/")      # one, or a list of alternatives
        allowed = up.get("methods", ["GET"])
        if method not in allowed:
            raise TaskError(422, "invalid_task", f"request.method for {name} must be one of {allowed}")
        if (not path.startswith(tuple(prefix) if isinstance(prefix, list) else prefix) or ".." in path or "@" in path or "//" in path
                or "\\" in path or "?" in path or "#" in path):
            raise TaskError(422, "invalid_task", f"request.path must start with {prefix} (put parameters in request.query)")
        q = req.get("query") or {}
        if not isinstance(q, dict) or not all(isinstance(v, (str, int, float, bool)) for v in q.values()):
            raise TaskError(422, "invalid_task", "request.query must be an object of scalar values")
        form, jbody = req.get("form"), req.get("body")
        if form is not None and (method != "POST" or jbody is not None or not isinstance(form, dict)
                                 or not all(isinstance(v, (str, int, float, bool)) for v in form.values())):
            raise TaskError(422, "invalid_task", "request.form must be an object of scalar values, on a POST without body")
        if up.get("graphql_read_only"):     # a shared token must not change anything on the account behind it
            gq = jbody.get("query") if isinstance(jbody, dict) else None
            if not isinstance(gq, str) or re.search(r"\b(mutation|subscription)\b", gq):
                raise TaskError(422, "invalid_task", f"{name} takes GraphQL queries only: request.body.query without mutation")
        spec = {"method": method, "path": path, "query": q, "body": jbody}
        if form is not None:
            spec["form"] = form
        text = json.dumps(spec)
        if len(text) > 65536:
            raise TaskError(413, "input_too_large", "request is over 64 KB")
        return spec

    def _normalise(self, body: dict, now: float) -> dict:
        if isinstance(body, dict) and body.get("upstream"):
            spec = self._http_task(body)
            body = dict(body, prompt=f"{spec['method']} {body['upstream']}{spec['path']}", needs=[f"upstream:{body['upstream']}"],
                        min_tier="lite", context_tokens=1, output={"format": "json", "max_tokens": 1})
            body["input"] = {"text": json.dumps(spec)}
        elif not isinstance(body, dict) or not isinstance(body.get("prompt"), str) or not body["prompt"].strip():
            raise TaskError(422, "invalid_task", "prompt is required")
        http = bool(body.get("upstream"))
        inp = body.get("input") or {}
        text, ref = inp.get("text"), inp.get("ref")
        if text is not None and not isinstance(text, str):
            raise TaskError(422, "invalid_task", "input.text must be a string")
        if text and len(text) > MAX_INPUT_CHARS:
            raise TaskError(413, "input_too_large", f"inline input over {MAX_INPUT_CHARS} chars; use input.ref")
        if ref:
            try:
                netsafe.check_url(ref, **({"resolve": self._resolver} if self._resolver else {}))
            except netsafe.UnsafeURL as e:
                raise TaskError(422, "input_ref_unsafe", str(e))
        images = inp.get("images") or None
        if images is not None:
            if http or body.get("judge") is not None:
                raise TaskError(422, "invalid_task", "input.images does not go with upstream or judge")
            if not isinstance(images, list) or len(images) > MAX_IMAGES or not all(isinstance(i, str) for i in images):
                raise TaskError(422, "invalid_task", f"input.images must be a list of at most {MAX_IMAGES} data URLs")
            if any(len(i) > MAX_IMAGE_CHARS for i in images):
                raise TaskError(413, "input_too_large", f"an image over {MAX_IMAGE_CHARS} characters as a data URL; make it smaller")
            if not all(IMAGE_URL.fullmatch(i) for i in images):
                raise TaskError(422, "invalid_task", "each image must be data:image/jpeg;base64,... (or png, webp), without line breaks")
        needs = body.get("needs") or ["text"]
        if not isinstance(needs, list) or not all(isinstance(n, str) for n in needs):
            raise TaskError(422, "invalid_task", "needs must be a list of strings")
        min_tier = body.get("min_tier", "lite")
        if min_tier not in TIERS:
            raise TaskError(422, "invalid_task", f"min_tier must be one of {sorted(TIERS, key=TIERS.get)}")
        mode = body.get("mode", "idle")
        if mode not in ("interactive", "normal", "idle"):
            raise TaskError(422, "invalid_task", "mode must be interactive, normal or idle")
        priority = int(body.get("priority", 50))
        if not 0 <= priority <= 100:
            raise TaskError(422, "invalid_task", "priority must be 0-100")
        out = body.get("output") or {"format": "text"}
        if out.get("format", "text") not in ("text", "json"):
            raise TaskError(422, "invalid_task", "output.format must be text or json")
        out = {"format": out.get("format", "text"), "schema": out.get("schema"),
               "max_tokens": int(out.get("max_tokens", 1024)), **({"complete": True} if out.get("complete") else {})}
        if not http:
            if out["format"] == "json" and "json" not in needs:
                needs = needs + ["json"]
            if "text" not in needs:
                needs = ["text"] + needs
            if images and "vision" not in needs:
                needs = needs + ["vision"]
        ctx = body.get("context_tokens") or (estimate_tokens(body["prompt"] + (text or "")) + out["max_tokens"] + IMAGE_TOKENS * len(images or []))
        cb = body.get("callback")
        if cb:
            try:
                netsafe.check_url(cb.get("url", ""), **({"resolve": self._resolver} if self._resolver else {}))
            except netsafe.UnsafeURL as e:
                raise TaskError(422, "callback_url_unsafe", str(e))
            ev = cb.get("events") or ["done", "failed", "expired", "cancelled"]
            if not set(ev) <= set(EVENT_NAMES):
                raise TaskError(422, "invalid_task", f"callback.events must be within {EVENT_NAMES}")
            cb = {"url": cb["url"], "events": ev}
        try:
            nb, ex = parse_ts(body.get("not_before")), parse_ts(body.get("expires_at"))
        except ValueError:
            raise TaskError(422, "invalid_task", "not_before/expires_at must be ISO-8601")
        if ex is not None and ex <= now:
            raise TaskError(422, "invalid_task", "expires_at is in the past")
        grp, aff = body.get("group"), body.get("affinity")
        if grp is not None and (not isinstance(grp, str) or not grp.strip() or len(grp) > 128):
            raise TaskError(422, "invalid_task", "group must be a non-empty string of at most 128 characters")
        if aff not in (None, "none", "prefer", "require"):
            raise TaskError(422, "invalid_task", "affinity must be none, prefer or require")
        aff = aff or "none"
        if aff != "none" and not grp:
            raise TaskError(422, "invalid_task", "affinity prefer/require needs a group")
        try:
            aw = float(body.get("affinity_wait_s", 1800))
            mq = None if body.get("min_quality") is None else float(body["min_quality"])
            temp = None if body.get("temperature") is None else float(body["temperature"])
        except (TypeError, ValueError):
            raise TaskError(422, "invalid_task", "affinity_wait_s, min_quality and temperature must be numbers")
        if not 0 <= aw <= 7 * 86400:
            raise TaskError(422, "invalid_task", "affinity_wait_s must be 0 to 604800")
        if mq is not None and not 0 <= mq <= 1:
            raise TaskError(422, "invalid_task", "min_quality must be between 0 and 1")
        if temp is not None and not 0 <= temp <= 2:
            raise TaskError(422, "invalid_task", "temperature must be between 0 and 2")
        sysm = body.get("system")
        if sysm is not None and (not isinstance(sysm, str) or len(sysm) > MAX_INPUT_CHARS):
            raise TaskError(422, "invalid_task", "system must be a string")
        cache = body.get("cache", False)
        if not http and cache not in (True, False, None, "keep"):
            raise TaskError(422, "invalid_task", 'cache must be true, false or "keep"')
        if not http and cache and ref:
            raise TaskError(422, "invalid_task", "cache needs inline input.text: the text behind input.ref can change")
        judge = body.get("judge")
        if judge is not None:
            s, crit = (judge.get("sample"), judge.get("criteria")) if isinstance(judge, dict) else (None, None)
            if http or not isinstance(s, (int, float)) or isinstance(s, bool) or not 0 < s <= 1 or not isinstance(crit, (str, type(None))):
                raise TaskError(422, "invalid_task", 'judge must be {"sample": more than 0 and at most 1, "criteria": optional text}')
            judge = {"sample": s, "criteria": crit and crit[:2000]}
        return {"judge": judge, "cache": None if http else cache, "kind": str(body.get("kind") or "task"), "key": body.get("key"), "prompt": body["prompt"],
                "group": grp.strip() if grp else None, "affinity": "none" if http else aff, "affinity_wait_s": aw,
                "min_quality": mq, "temperature": temp, "system": sysm or None,
                "task_filters": self._parse_filters(body, "task"),
                "input_text": text, "input_ref": ref, "images": images, "needs": sorted(set(needs)), "min_tier": min_tier,
                "context_tokens": int(ctx), "priority": priority, "mode": mode, "not_before": nb, "expires_at": ex,
                "max_attempts": max(1, min(10, int(body.get("max_attempts", 3)))),
                "max_cost_usd": float(body.get("max_cost_usd", 0)), "output": out, "callback": cb,
                "metadata": body.get("metadata")}

    def submit(self, client: dict, body: dict) -> tuple[int, dict]:
        now = self.clock()
        t = self._normalise(body, now)
        t["filters"] = self._narrow(self.client_policy(client), t["task_filters"])
        capable, left = self._resolve_capable(client, t, self.reg.candidates(self.env))
        if t["affinity"] != "none" and (client["client_id"], t["group"]) not in self._pins and t["filters"]["models"]:
            first = next((m for m in t["filters"]["models"] if m in {c.model.name for c in left}), None)
            if first:           # a group may start on a chosen model: list order is the preference
                with self._db() as pc:
                    self._set_pin(pc, client["client_id"], t["group"], first)
        hd = {k: t[k] for k in ("prompt", "input_text", "input_ref", "needs", "min_tier", "output", "mode", "max_cost_usd")}
        for k, v in (("system", t["system"]), ("temperature", t["temperature"]), ("group", t["group"]),
                     ("min_quality", t["min_quality"]), ("images", t["images"]), ("affinity", None if t["affinity"] == "none" else t["affinity"]),
                     ("filters", None if t["filters"] == self._parse_filters(None, "") | {"data": "any"} else t["filters"])):
            if v is not None:           # new fields join the hash only when used, so older keys keep their hash
                hd[k] = v
        h = hashlib.sha256(json.dumps(hd, sort_keys=True).encode()).hexdigest()
        with self._db() as c:
            if client.get("daily_cap"):
                n = c.execute("SELECT COUNT(*) n FROM tasks WHERE client_id=? AND queued_at>?",
                              (client["client_id"], now - 86400)).fetchone()["n"]
                if n >= client["daily_cap"]:
                    raise TaskError(429, "client_cap", f"daily cap of {client['daily_cap']} tasks reached")
            old, bad = None, None
            if t["key"] is not None:
                old = c.execute("SELECT * FROM tasks WHERE client_id=? AND kind=? AND key=?",
                                (client["client_id"], t["kind"], t["key"])).fetchone()
            if old:
                same = old["payload_hash"] == h
                if not body.get("replace"):
                    if same:
                        return 200, self._view(old)
                    raise TaskError(409, "key_conflict", "this key exists with a different payload; set replace:true")
                if old["status"] in ("running",):
                    raise TaskError(409, "task_running", "cannot replace a running task")
                c.execute("DELETE FROM tasks WHERE task_id=?", (old["task_id"],))
                c.execute("DELETE FROM task_images WHERE task_id=?", (old["task_id"],))
                score = next((x["score"] for x in reversed(self.perf.task_runs(old["task_id"])) if x["score"] is not None), None) if self.perf else None
                if score is not None and score < 0.5 and t["affinity"] != "require" and any(x.model.name != old["model_used"] for x in left):
                    bad = old["model_used"]            # the client rejected this model's answer: another one tries
            tid = "tsk_" + uuid.uuid4().hex[:20]
            ck = self._model_cache_key(t) if t["cache"] else None
            c.execute("""INSERT INTO tasks (task_id, client_id, kind, key, status, priority, mode, prompt, input_text,
                input_ref, needs, min_tier, context_tokens, max_cost_usd, max_attempts, output, callback, metadata,
                payload_hash, not_before, expires_at, queued_at, filters, grp, affinity, affinity_wait_s, min_quality,
                system, temperature, cache_key, cache_keep, judge)
                VALUES (?,?,?,?,'queued',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (tid, client["client_id"], t["kind"], t["key"], t["priority"], t["mode"], t["prompt"],
                       t["input_text"], t["input_ref"], json.dumps(t["needs"]), t["min_tier"], t["context_tokens"],
                       t["max_cost_usd"], t["max_attempts"], json.dumps(t["output"]), json.dumps(t["callback"]),
                       json.dumps(t["metadata"]), h, t["not_before"], t["expires_at"], now,
                       json.dumps(t["filters"]), t["group"], t["affinity"], t["affinity_wait_s"], t["min_quality"],
                       t["system"], t["temperature"], ck, int(t["cache"] == "keep"), json.dumps(t["judge"]) if t["judge"] else None))
            if t["images"]:         # in a table of their own: the matcher reads the rows of the queue all the time
                c.execute("INSERT INTO task_images VALUES (?,?)", (tid, json.dumps(t["images"])))
            if bad:
                c.execute("UPDATE tasks SET excluded_models=? WHERE task_id=?", (json.dumps([bad]), tid))
            row = c.execute("SELECT * FROM tasks WHERE task_id=?", (tid,)).fetchone()
            self._event(c, row, now)
            hit = c.execute("SELECT * FROM http_cache WHERE client_id=? AND h=? AND expires_at>?",
                            (client["client_id"], ck or self._cache_key(t["input_text"]), now)).fetchone() \
                if ck or (body.get("upstream") and body.get("cache", True)) else None
            if hit and ck and t["affinity"] == "require":       # one job, one model: also for answers from the cache
                pin = self._pin(row)
                if pin is None and hit["model"] in {x.model.name for x in left}:
                    self._set_pin(c, client["client_id"], t["group"], hit["model"])
                elif pin != hit["model"]:
                    hit = None
            if hit:                      # same request by the same client while the answer is kept: no call, no quota
                if t["cache"] == "keep":
                    c.execute("UPDATE http_cache SET keep=1 WHERE client_id=? AND h=?", (client["client_id"], ck))
                self._finish(c, row, "done", now, json.loads(hit["result"]),
                             {"input_tokens": 0, "output_tokens": 0, "cached": True, "cached_at": iso(hit["stored_at"])},
                             hit["model"] or f"up:{body['upstream']}")
                row = c.execute("SELECT * FROM tasks WHERE task_id=?", (tid,)).fetchone()
            unknown = sorted(set(body) - TASK_FIELDS)
            return 202, {**self._view(row), **({"ignored_fields": unknown} if unknown else {})}

    @staticmethod
    def _cache_key(spec_text: str) -> str:
        return hashlib.sha256(json.dumps(json.loads(spec_text), sort_keys=True).encode()).hexdigest()

    def cache_http(self, row, result: dict, ttl_s: float):
        """Remember an upstream answer for this client only: another client's input is not disclosed by a hit."""
        now = self.clock()
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO http_cache (client_id, h, result, stored_at, expires_at) VALUES (?,?,?,?,?)",
                      (row["client_id"], self._cache_key(row["input_text"]), json.dumps(result), now, now + ttl_s))

    @staticmethod
    def _model_cache_key(t: dict) -> str:
        """Everything that decides the answer or who may give it. The text itself is not stored, only this hash."""
        d = {k: t[k] for k in ("kind", "prompt", "input_text", "system", "temperature", "output", "needs", "min_tier",
                               "context_tokens", "max_cost_usd", "min_quality", "filters")}
        if t["images"]:
            d["images"] = t["images"]
        return "m:" + hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    def drop_cached(self, client_id: str, task_ids: list, keep_too: bool = True):
        with self._db() as c:
            for tid in task_ids:
                c.execute("""DELETE FROM http_cache WHERE client_id=? AND (? OR keep=0) AND h=(
                    SELECT cache_key FROM tasks WHERE task_id=? AND client_id=? AND status='done')""",
                          (client_id, keep_too, tid, client_id))

    def validate(self, client: dict, body: dict) -> dict:
        """Dry run of submit: nothing is stored. Shows what the task would be normalised to, which models
        could ever serve it, and which of those could take it right now."""
        now = self.clock()
        t = self._normalise(body, now)
        t["filters"] = self._narrow(self.client_policy(client), t["task_filters"])
        cands = self.reg.candidates(self.env)
        every, capable = self._resolve_capable(client, t, cands)
        mode = t["mode"] if t["mode"] != "idle" else "idle"
        rows, soonest = [], None
        for c in capable:
            d = self.gate.check(c, t["context_tokens"], mode, now)
            why = self.canary and self.canary.blocked(c)
            rows.append({"candidate": c.key, "tier": c.model.tier, "can_run_now": d.allowed and not why,
                         "reasons": d.reasons + ([why] if why else []),
                         "retry_at": iso(d.wait_until)})
            if d.wait_until and (soonest is None or d.wait_until < soonest):
                soonest = d.wait_until
        free = [r for r in rows if r["can_run_now"]]
        held = [f"{c.key} ({why})" for c in capable if (why := self.canary and self.canary.blocked(c))]
        eff = {k: t[k] for k in ("kind", "key", "needs", "min_tier", "context_tokens", "priority", "mode",
                                 "max_attempts", "max_cost_usd", "not_before", "expires_at")}
        eff["not_before"], eff["expires_at"] = iso(eff["not_before"]), iso(eff["expires_at"])
        eff.update(group=t["group"], affinity=t["affinity"], min_quality=t["min_quality"], filters=t["filters"],
                   temperature=t["temperature"], has_system=bool(t["system"]))
        return {"valid": True, "ignored_fields": sorted(set(body) - TASK_FIELDS), "normalised": dict(eff, output=t["output"], callback=t["callback"]),
                "capable_models": sorted({c.model.name for c in capable}), "candidates": rows,
                "removed_by_filters": self._removed_list(every, t["filters"]),
                "summary": (f"{len(free)} candidate(s) have a free slot now" if free else
                            f"every model this task may use has not passed its last check, so none is used until it does: {', '.join(held)}"
                            if len(held) == len(rows) else
                            f"no free slot yet; earliest {iso(soonest)}" if soonest else "no free slot and no known refill time")}

    def submit_batch(self, client: dict, items: list) -> list:
        if len(items) > 500:
            raise TaskError(413, "batch_too_large", "at most 500 tasks per batch")
        out = []
        for i, it in enumerate(items):
            try:
                st, body = self.submit(client, it)
                out.append({"index": i, "http_status": st, "task": body})
            except TaskError as e:
                out.append({"index": i, "http_status": e.status, **e.body})
        return out

    # ---- views ---------------------------------------------------------
    def _view(self, r, with_result=True) -> dict:
        j = lambda v: json.loads(v) if v else None
        result = j(r["result"]) if with_result else None
        if result and "base64" in (result.get("http") or {}):      # bytes are fetched, never inlined in JSON
            h = {k: v for k, v in result["http"].items() if k != "base64"}
            result = {"http": dict(h, content_url=f"/api/v1/tasks/{r['task_id']}/content")}
        err = j(r["error"])
        return {"task_id": r["task_id"], "kind": r["kind"], "key": r["key"], "status": r["status"],
                "result": result, "model_used": r["model_used"], "usage": j(r["usage"]), "attempts": r["attempts"],
                "queued_at": iso(r["queued_at"]), "started_at": iso(r["started_at"]),
                "finished_at": iso(r["finished_at"]), "error": err, "metadata": j(r["metadata"]),
                "priority": r["priority"], "mode": r["mode"], "not_before": iso(r["not_before"]),
                "expires_at": iso(r["expires_at"]), "acked": bool(r["acked"]), "held_until": iso(self._held_until(r)),
                "group": r["grp"], "affinity": r["affinity"] if r["grp"] else None,
                "pinned_model": self._pin(r), "pinned_model_moved": self._moves.get((r["client_id"], r["grp"])) if self._pin(r) else None,
                "affinity_met": None if r["affinity_met"] is None else bool(r["affinity_met"])}

    def _held_until(self, r) -> float | None:
        """When the plain API that a queued task needs can answer again, if that is a minute or more away: the provider refused,
        or a limit is used up. A client can then pause its run."""
        if r["status"] != "queued" or not r["needs"].startswith('["upstream:'):
            return None
        now = self.clock()
        for cand in self.reg.candidates(self.env):
            if cand.key.startswith("up:") and self.static_ok(r, cand):
                until = self.gate.check(cand, r["context_tokens"], self.gate_modes(r, cand, now)[0], now).wait_until
                return until if until and until >= now + 60 else None

    def _event(self, conn, r, now, status=None):
        """Record a state change for the pull feed and queue a callback if subscribed."""
        view = self._view(r)
        st = status or r["status"]
        size = len(json.dumps(view["result"])) if view["result"] is not None else 0
        if size > RESULT_INLINE_MAX:
            view["result"], view["result_url"] = None, f"/api/v1/tasks/{r['task_id']}"
        body = dict(view, event=f"task.{st}", attempt=r["attempts"])
        cur = conn.execute("INSERT INTO events (client_id, task_id, type, body, created_at) VALUES (?,?,?,?,?)",
                           (r["client_id"], r["task_id"], f"task.{st}", json.dumps(body), now))
        cb = json.loads(r["callback"]) if r["callback"] else None
        if cb and st in cb["events"]:
            conn.execute("""INSERT INTO deliveries (client_id, task_id, event_seq, url, body, event, due_at, delivery_id)
                VALUES (?,?,?,?,?,?,?,?)""", (r["client_id"], r["task_id"], cur.lastrowid, cb["url"],
                                              json.dumps(body), f"task.{st}", now, uuid.uuid4().hex))

    def get(self, client_id: str, task_id: str) -> dict | None:
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=? AND client_id=?", (task_id, client_id)).fetchone()
        return self._view(r) if r else None

    def content(self, client_id: str, task_id: str) -> tuple[bytes, str] | None:
        """(bytes, content type) of a binary upstream answer."""
        with self._db() as c:
            r = c.execute("SELECT result FROM tasks WHERE task_id=? AND client_id=?", (task_id, client_id)).fetchone()
        h = (json.loads(r["result"]) if r and r["result"] else {}).get("http") or {}
        return (base64.b64decode(h["base64"]), h["content_type"]) if "base64" in h else None

    def list(self, client_id, status=None, kind=None, since=None, limit=100, group=None) -> list:
        q, a = "SELECT * FROM tasks WHERE client_id=?", [client_id]
        for col, v in (("status", status), ("kind", kind), ("grp", group)):
            if v:
                q += f" AND {col}=?"
                a.append(v)
        if since:
            q += " AND COALESCE(finished_at, queued_at)>=?"
            a.append(parse_ts(since))
        with self._db() as c:
            rows = c.execute(q + " ORDER BY queued_at DESC LIMIT ?", a + [min(limit, 500)]).fetchall()
        return [self._view(r, with_result=False) for r in rows]

    def answers(self, client_id: str, kind=None, key=None, below=None, since=None, before=None, limit=100) -> dict:
        """Who answered what, with the client's score and without the text, newest first. It reads the run ledger and the
        events, so acknowledged and replaced tasks are listed too."""
        limit, seen, out, last = max(1, min(limit, 500)), set(), [], None
        with self._db() as c:
            for r in self.perf.answered(parse_ts(since) or self.clock() - 86400, kind, before):
                if r["task_id"] in seen:            # an earlier run of a task: the score belongs to its last one
                    continue
                seen.add(r["task_id"])
                if below is not None and (r["score"] is None or r["score"] >= below):
                    continue
                ev = c.execute("SELECT body FROM events WHERE task_id=? AND client_id=? LIMIT 1", (r["task_id"], client_id)).fetchone()
                k = json.loads(ev["body"])["key"] if ev else None
                if not ev or (key is not None and k != key):
                    continue
                if len(out) == limit:
                    return {"answers": out, "next": last}
                out.append({"task_id": r["task_id"], "kind": r["kind"], "key": k, "model": r["model"], "score": r["score"], "at": iso(r["ts"])})
                last = r["id"]
        return {"answers": out, "next": None}

    def last_event(self, client_id: str) -> int:
        with self._db() as c:
            return c.execute("SELECT COALESCE(MAX(seq),0) FROM events WHERE client_id=?", (client_id,)).fetchone()[0]

    def events_since(self, client_id: str, cursor: int = 0, limit: int = 100) -> dict:
        with self._db() as c:
            rows = c.execute("SELECT seq, body FROM events WHERE client_id=? AND seq>? ORDER BY seq LIMIT ?",
                             (client_id, cursor, min(limit, 500))).fetchall()
        evs = [dict(json.loads(r["body"]), cursor=str(r["seq"])) for r in rows]
        return {"events": evs, "cursor": str(rows[-1]["seq"]) if rows else str(cursor)}

    # ---- management ----------------------------------------------------
    def cancel(self, client_id: str, task_id: str) -> dict:
        now = self.clock()
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=? AND client_id=?", (task_id, client_id)).fetchone()
            if not r:
                raise TaskError(404, "not_found", "no such task")
            if r["status"] == "running":
                raise TaskError(409, "task_running", "cannot cancel a running task")
            if r["status"] in FINAL:
                return self._view(r)
            self._finish(c, r, "cancelled", now, error=None)
            return self._view(c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone())

    def patch(self, client_id: str, task_id: str, body: dict) -> dict:
        sets, a = [], []
        extra = sorted(set(body) - {"priority", "mode", "not_before", "expires_at"})
        if extra:
            raise TaskError(422, "invalid_task", f"cannot change {', '.join(extra)}; only priority, mode, not_before, expires_at")
        try:
            if "priority" in body:
                p = int(body["priority"])
                if not 0 <= p <= 100:
                    raise ValueError
                sets.append("priority=?"); a.append(p)
            if "mode" in body:
                if body["mode"] not in ("interactive", "normal", "idle"):
                    raise ValueError
                sets.append("mode=?"); a.append(body["mode"])
            for f in ("not_before", "expires_at"):
                if f in body:
                    sets.append(f"{f}=?"); a.append(parse_ts(body[f]))
        except (ValueError, TypeError):
            raise TaskError(422, "invalid_task", "priority must be 0-100; mode interactive, normal or idle; times ISO-8601")
        if not sets:
            raise TaskError(422, "invalid_task", "nothing to change")
        with self._db() as c:
            r = c.execute("SELECT status FROM tasks WHERE task_id=? AND client_id=?", (task_id, client_id)).fetchone()
            if not r:
                raise TaskError(404, "not_found", "no such task")
            if r["status"] != "queued":
                raise TaskError(409, "not_queued", f"task is {r['status']}")
            c.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE task_id=?", a + [task_id])
            return self._view(c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone())

    def ack(self, client_id: str, task_ids: list) -> int:
        n = 0
        with self._db() as c:
            for tid in task_ids:
                cur = c.execute("""UPDATE tasks SET acked=1, result=NULL, input_text=NULL WHERE task_id=? AND client_id=?
                    AND status IN ('done','failed','expired','cancelled')""", (tid, client_id))
                n += cur.rowcount
        self.drop_cached(client_id, task_ids, keep_too=False)
        return n

    # ---- state transitions (worker) ------------------------------------
    def _finish(self, c, r, status, now, result=None, usage=None, model=None, error=None):
        c.execute("""UPDATE tasks SET status=?, finished_at=?, result=?, usage=?, model_used=COALESCE(?, model_used),
            error=?, input_text=NULL WHERE task_id=?""",
                  (status, now, json.dumps(result) if result is not None else None,
                   json.dumps(usage) if usage else None, model, json.dumps(error) if error else None, r["task_id"]))
        c.execute("DELETE FROM task_images WHERE task_id=?", (r["task_id"],))
        self._event(c, c.execute("SELECT * FROM tasks WHERE task_id=?", (r["task_id"],)).fetchone(), now)

    def images(self, task_id: str) -> list:
        with self._db() as c:
            r = c.execute("SELECT urls FROM task_images WHERE task_id=?", (task_id,)).fetchone()
        return json.loads(r[0]) if r else []

    def requeue_running(self) -> int:
        """After a restart: running tasks go back to queued; the interrupted attempt is not counted."""
        with self._db() as c:
            return c.execute("""UPDATE tasks SET status='queued', attempts=MAX(0, attempts-1), started_at=NULL
                WHERE status='running'""").rowcount

    def expire_due(self) -> int:
        now = self.clock()
        n = 0
        with self._db() as c:
            for r in c.execute("SELECT * FROM tasks WHERE status='queued' AND expires_at IS NOT NULL AND expires_at<=?",
                               (now,)).fetchall():
                self._finish(c, r, "expired", now, error={"code": "expired", "message": "expired before it could run",
                                                          "retryable": False})
                n += 1
        return n

    def _may_pin(self, r, model: str) -> bool:
        """A group follows a model with good results for its kind of task: not an untested or clearly weaker one, nor one
        with fewer than PIN_CALLS calls left this hour, while a proven model (fitness 0.5 or more) can do better."""
        if r["affinity"] == "require" or not self.perf:
            return True
        now, mine = self.clock(), self._fitness(model, r) or 0
        room = lambda c: min(x for x in capacity.candidate_calls(self.gate, self.perf, c, 3600, r["context_tokens"], now,
                                                                 mode=r["mode"])[:2] if x is not None)
        cands = self.reg.candidates(self.env)
        tight = sum(room(c) for c in cands if c.model.name == model) < PIN_CALLS
        for c in cands:
            fit = self._fitness(c.model.name, r) or 0
            if (fit >= UNTESTED and c.model.name != model and self.static_ok(r, c) and (
                    mine < UNTESTED or fit - mine >= PIN_GAP or (tight and mine - fit < PIN_GAP and room(c) >= PIN_CALLS))):
                d = self.gate.check(c, r["context_tokens"], self.gate_modes(r, c, now)[0], now)
                if d.allowed or (d.wait_until and d.wait_until <= now + 3600):
                    return False
        return True

    def claim(self, task_id: str, cand) -> dict | None:
        now = self.clock()
        with self._db() as c:
            cur = c.execute("""UPDATE tasks SET status='running', started_at=?, model_used=?, attempts=attempts+1
                WHERE task_id=? AND status='queued'""", (now, cand.model.name, task_id))
            if not cur.rowcount:
                return None
            r = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if r["grp"] and r["affinity"] in ("prefer", "require"):
                if not self._pin(r) and self._may_pin(r, cand.model.name):
                    self._set_pin(c, r["client_id"], r["grp"], cand.model.name)      # the first claim fixes the group's model
                pin = self._pin(r)
                c.execute("UPDATE tasks SET affinity_met=? WHERE task_id=?",
                          (int(pin == cand.model.name) if pin else None, task_id))
                r = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            self._event(c, r, now)
            day = time.strftime("%Y-%m-%d", time.gmtime(now))
            c.execute("""INSERT INTO slot_stats (candidate, day, used) VALUES (?,?,1)
                ON CONFLICT(candidate, day) DO UPDATE SET used=used+1""", (cand.key, day))
        return dict(r)

    def complete(self, task_id: str, result: dict, usage: dict, model: str):
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            now = self.clock()
            pin = self._pin(r) if r["affinity"] == "prefer" else None
            if pin not in (None, model) and self._may_pin(r, model):
                why = None                  # the pin never delivered, or is no longer good enough: follow the work
                if self._below_quality(r, pin):
                    why = f"its mean score for {r['kind']} ({self.perf.quality(pin, r['kind'])['score']}) is below min_quality {r['min_quality']}"
                elif not c.execute("SELECT 1 FROM tasks WHERE client_id=? AND grp=? AND status='done' AND model_used=? LIMIT 1",
                                   (r["client_id"], r["grp"], pin)).fetchone():
                    why = "it had not delivered any task of this group when another model did"
                if why:
                    self._set_pin(c, r["client_id"], r["grp"], model, force=True, why=why)
            self._finish(c, r, "done", now, result=result, usage=usage, model=model)
            if r["cache_key"] and not usage.get("truncated"):
                c.execute("INSERT OR REPLACE INTO http_cache VALUES (?,?,?,?,?,?,?)",
                          (r["client_id"], r["cache_key"], json.dumps(result), now, now + RESULT_CACHE_S, model,
                           r["cache_keep"]))

    def fail(self, task_id: str, code: str, message: str, retryable: bool = False):
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            self._finish(c, r, "failed", self.clock(),
                         error={"code": code, "message": message[:500], "retryable": retryable})

    def retry_later(self, task_id: str, delay: float = 0, count_attempt: bool = True, exclude_model: str | None = None,
                    min_context: int | None = None):
        """Back to the queue. A 429 or a context re-match does not count as an attempt."""
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            ex = json.loads(r["excluded_models"])
            if exclude_model and exclude_model not in ex:
                ex.append(exclude_model)
            c.execute("""UPDATE tasks SET status='queued', started_at=NULL, retry_at=?, attempts=attempts-?,
                excluded_models=?, min_context=MAX(min_context, ?) WHERE task_id=?""",
                      (self.clock() + delay, 0 if count_attempt else 1, json.dumps(ex), min_context or 0, task_id))
            self._event(c, c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone(), self.clock())

    def attempts_left(self, row) -> bool:
        return row["attempts"] < row["max_attempts"]

    def row(self, task_id: str):
        with self._db() as c:
            return c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()

    # ---- matching ------------------------------------------------------
    def _recent_runs(self, now) -> dict:
        """(client, is it an upstream call) -> its share (0 to 1, by weight) of the calls started in the last hour."""
        with self._db() as c:
            w = {r["client_id"]: max(r["weight"] or 1.0, 0.01) for r in c.execute("SELECT client_id, weight FROM clients")}
            n = {(r["client_id"], r["up"]): r["n"] / w.get(r["client_id"], 1.0) for r in c.execute(
                """SELECT client_id, needs LIKE '["upstream:%' up, COUNT(*) n FROM tasks WHERE started_at>? GROUP BY 1, 2""", (now - 3600,))}
        total = {up: sum(v for k, v in n.items() if k[1] == up) for up in (0, 1)}
        return {k: v / (total[k[1]] + 10) for k, v in n.items()}         # + 10: a handful of calls is not heavy use

    def _queued(self, now, limit=100) -> list:
        """The first `limit` tasks per client, need, tier, mode and filters, so a large batch never hides other tasks. The groups come
        from an index alone: reading every row (with its prompt) took seconds for a backlog of 40000."""
        with self._db() as c:
            rows, left = [], self._idle_left(c, now)
            for g in c.execute("""SELECT DISTINCT client_id, needs, min_tier, mode, filters FROM tasks INDEXED BY tasks_waiting
                    WHERE status='queued'""").fetchall():
                rows += c.execute("""SELECT * FROM tasks INDEXED BY tasks_waiting WHERE status='queued' AND client_id=? AND needs=?
                    AND min_tier=? AND mode=? AND filters IS ? AND COALESCE(not_before,0)<=? AND retry_at<=? AND (expires_at IS NULL OR expires_at>?)
                    ORDER BY priority DESC, queued_at LIMIT ?""", (*g, now, now, now, limit)).fetchall()
        out = []
        for r in sorted(rows, key=lambda r: (-r["priority"], r["queued_at"])):
            if r["mode"] == "idle" and r["client_id"] in left and not r["needs"].startswith('["upstream:'):
                if left[r["client_id"]] <= 0:
                    continue
                left[r["client_id"]] -= 1                       # one pass may start all of them
            out.append(r)
        return out

    def effective_priority(self, r, now, recent) -> float:
        """Modes first, then priority, age (+2 per hour, at most 60) and fair share: up to 150 less for the client that got
        the most of the last hour's calls. That is more than age can give, so an old backlog never shuts out a new client."""
        age = min(60.0, (now - r["queued_at"]) / 3600 * 2)
        return (r["priority"] + age - 150 * recent.get((r["client_id"], int(r["needs"].startswith('["upstream:'))), 0)
                + {"interactive": 400, "normal": 70}.get(r["mode"], 0))

    def gate_modes(self, r, cand, now) -> list:
        """Gate modes to try, in order. interactive: whole budget. normal: above the reserve.
        idle: only lost capacity, but promoted to normal in the last 10 % of its lifetime so a deadline
        task is not dropped waiting for slack. A normal task that has waited STARVATION_S may use the
        reserve once per STARVATION_S per model, so it still progresses under sustained interactive load."""
        mode = r["mode"]
        if mode == "idle" and r["expires_at"] and r["expires_at"] > r["queued_at"]:
            if now >= r["expires_at"] - PROMOTE_FRACTION * (r["expires_at"] - r["queued_at"]):
                mode = "normal"
        if mode == "interactive":
            return ["interactive"]
        if mode == "idle":
            return ["idle"]
        modes = ["normal"]
        if now - r["queued_at"] >= STARVATION_S and now - self._guarantee.get(cand.key, 0) >= STARVATION_S:
            modes.append("guarantee")
        return modes

    def gate_allows(self, r, cand, now) -> bool:
        for m in self.gate_modes(r, cand, now):
            if m == "guarantee":
                if self.gate.check(cand, r["context_tokens"], "interactive", now).allowed:
                    self._guarantee[cand.key] = now
                    return True
            elif self.gate.check(cand, r["context_tokens"], m, now).allowed:
                return True
        return False

    def _open(self, r, cand, now) -> bool:
        """Could this candidate start even the smallest task of this mode now? One answer for all tasks of a pass."""
        return any(self.gate.once(("open", cand.key, m), lambda: self.gate.check(cand, 0, m, now).allowed)
                   for m in ("interactive" if m == "guarantee" else m for m in self.gate_modes(r, cand, now)))

    def static_ok(self, r, cand) -> bool:
        """Capability, tier, context, cost, filter and quality rules (not current quota)."""
        return self.gate.once(("static", r["task_id"], cand.key), lambda: self.removed_reason(r, cand) is None)

    def removed_reason(self, r, cand) -> str | None:
        """Why this task can never run on this candidate (None = it can). Used by the matcher, validate and explain."""
        if r["excluded_models"] != "[]" and cand.model.name in json.loads(r["excluded_models"]):
            return "excluded_for_task"
        why = self.gate.once(("filters", r["filters"], cand.key), lambda: (          # the same for hundreds of waiting tasks
            self.reg.filter_reason(self._filters(r), cand) or (self.canary and self.canary.blocked(cand))))
        if why:
            return why
        out = json.loads(r["output"])["max_tokens"]
        if r["affinity"] == "require" and self._pin(r) not in (None, cand.model.name):
            return "affinity_pin"
        if not self.reg.capable(json.loads(r["needs"]), r["min_tier"], r["context_tokens"], r["max_cost_usd"],
                                out, r["min_context"], cands=[cand]):
            return "not_capable"
        if self._below_quality(r, cand.model.name):
            return "min_quality"
        return "beyond_learned_ceiling" if self._beyond_ceiling(r, cand, out) else None

    def _below_quality(self, r, model: str) -> bool:
        q = self.perf.quality(model, r["kind"]) if r["min_quality"] is not None and self.perf else None
        return bool(q) and q["score"] + q["margin"] < r["min_quality"]          # clearly below, not by one weak answer

    def _beyond_ceiling(self, r, cand, out) -> bool:
        """Learned ceiling (perf.py) rules the model out, but only while another capable model remains;
        with no alternative the task runs anyway, which also produces fresh data."""
        if not self.perf:
            return False
        ceil = self.perf.ceiling(cand.model.name)
        if not ceil or r["context_tokens"] - out <= ceil:
            return False
        needs, mt = json.loads(r["needs"]), r["min_tier"]
        for other in self._cands():
            if other.model.name == cand.model.name or other.model.name in json.loads(r["excluded_models"]):
                continue
            if not self.reg.capable(needs, mt, r["context_tokens"], r["max_cost_usd"], out, r["min_context"],
                                    cands=[other]):
                continue
            if (self.reg.filter_reason(self._filters(r), other) or (self.canary and self.canary.blocked(other))
                    or (r["affinity"] == "require" and self._pin(r) not in (None, other.model.name))):
                continue                 # not an alternative for this task
            oc = self.perf.ceiling(other.model.name)
            if not oc or r["context_tokens"] - out <= oc:
                return True
        return False

    def _cands(self) -> list:
        """All candidates with a key. One matcher pass asks some 350 times, and every key is looked up in the environment."""
        return self.gate.once(("cands",), lambda: self.reg.candidates(self.env))

    def lowest_tier(self, r) -> int:
        return self.gate.once(("tier", r["task_id"]), lambda: self._lowest_tier(r))

    def _lowest_tier(self, r) -> int:
        cands = self.reg.capable(json.loads(r["needs"]), r["min_tier"], r["context_tokens"], r["max_cost_usd"],
                                 json.loads(r["output"])["max_tokens"], r["min_context"],
                                 cands=self._cands())
        return self.reg.cheapest_tier(cands)

    def next_for(self, cand, now=None, queued=None, recent=None) -> dict | None:
        """The task a free slot on `cand` should take, or None.

        Highest effective priority wins; among equals the task for which this model is the
        lowest-tier model that qualifies goes first, so large models are not spent on work a
        smaller one could do."""
        now = self.clock() if now is None else now
        queued = self._queued(now) if queued is None else queued
        recent = self._recent_runs(now) if recent is None else recent
        elig = [r for r in queued if self._open(r, cand, now) and self.static_ok(r, cand)]
        if not elig:
            return None
        elig.sort(key=lambda r: (-round(self.effective_priority(r, now, recent)),
                                 0 if TIERS[cand.model.tier] == self.lowest_tier(r) else 1, r["queued_at"]))
        left = set()
        for r in elig:
            if (self.gate_allows(r, cand, now) and not self._prefer_waits(r, cand, now)
                    and not self._outpaced(r, cand, now) and not self._outclassed(r, cand, now, left)
                    and not self._unproven(r, cand, now) and not self._leaves_to_images(r, cand, now, queued)):
                return r
        return None

    def _scarce_vision(self, cand) -> bool:
        return "vision" in cand.model.features and any(rule.window_s >= 86400 for rule, _ in self.gate._rules(cand))

    def _leaves_to_images(self, r, cand, now, queued) -> bool:
        """The daily calls of a model that sees images go to waiting image tasks: an idle text task leaves them for up to
        BUSY_GRACE_S, when a model that is not needed for images can take it within a minute."""
        if (r["mode"] != "idle" or '"vision"' in r["needs"] or now - max(r["queued_at"], r["retry_at"]) >= BUSY_GRACE_S
                or not self._scarce_vision(cand)):
            return False
        if not self.gate.once(("images", cand.key), lambda: any(
                '"vision"' in q["needs"] and self.static_ok(q, cand) and self.gate_allows(q, cand, now) for q in queued)):
            return False
        for other in self._cands():
            if other.model.name != cand.model.name and not self._scarce_vision(other) and self.static_ok(r, other):
                d = self.gate.check(other, r["context_tokens"], "idle", now)
                if d.allowed or d.wait_until and d.wait_until <= now + 60:
                    return True
        return False

    def _prefer_waits(self, r, cand, now) -> bool:
        """affinity: prefer -> leave the task for the group's model, for at most affinity_wait_s since it was queued."""
        if r["affinity"] != "prefer":
            return False
        pin = self._pin(r)
        if not pin or pin == cand.model.name:
            return False
        wait = 1800 if r["affinity_wait_s"] is None else r["affinity_wait_s"]
        if now - r["queued_at"] >= wait or self._pin_unavailable(pin, now):
            return False
        # only worth waiting for a pinned model that could serve this task and has a slot before the wait ends
        for c in self._cands():
            if c.model.name == pin and self.removed_reason(r, c) is None:
                d = self.gate.check(c, r["context_tokens"], self.gate_modes(r, c, now)[0], now)
                if d.allowed or d.wait_until is None or d.wait_until <= r["queued_at"] + wait:
                    return True
        return False

    def sweep_pinned(self, now=None) -> int:
        """affinity: require -> a task whose pinned model is gone or parked fails with a distinct code."""
        now = self.clock() if now is None else now
        with self._db() as c:
            rows = c.execute("SELECT * FROM tasks INDEXED BY tasks_pinned WHERE status='queued' AND affinity='require'").fetchall()
        n = 0
        for r in rows:
            pin = self._pin(r)
            if pin and self._pin_unavailable(pin, now):
                self.fail(r["task_id"], "pinned_model_unavailable",
                          f"group {r['grp']!r} is pinned to {pin}, which is disabled or parked; restart the group "
                          f"with PUT /groups/{r['grp']} on another model", retryable=False)
                n += 1
        return n

    def _latency(self, model: str) -> dict | None:
        return self.gate.once(("latency", model), lambda: self.perf.latency(model))

    def _outpaced(self, r, cand, now) -> bool:
        """Step aside when this model is currently much slower than another model that could take the task right now
        (normal tasks: only for a large gain, and only for one about as good; idle tasks never).
        Bounded by SLOW_GRACE_S so a busy fast model cannot starve the task."""
        if r["mode"] == "idle" or not self.perf or now - r["queued_at"] >= SLOW_GRACE_S:
            return False
        mine = self._latency(cand.model.name)
        normal = r["mode"] == "normal"
        gap = SLOW_GAP_NORMAL_S if normal else SLOW_GAP_S
        if not mine or mine["p50_s"] < gap:
            return False
        for other in self._cands():
            if other.model.name == cand.model.name or not self.static_ok(r, other):
                continue
            lat = self._latency(other.model.name)
            if (lat and lat["p50_s"] * SLOW_FACTOR < mine["p50_s"] and mine["p50_s"] - lat["p50_s"] >= gap
                    and (not normal or (self._fitness(other.model.name, r) or 0) > (self._fitness(cand.model.name, r) or 0) - QUALITY_GAP)
                    and self.gate_allows(r, other, now)):
                return True
        return False

    def _fitness(self, model: str, r) -> float | None:
        """perf.fitness of a model for this task: its kind and its input size."""
        return self.perf.fitness(model, r["kind"], tokens=r["context_tokens"] - json.loads(r["output"])["max_tokens"])

    def much_faster(self, a, b, r) -> bool:
        """Model b takes over SLOT_FACTOR times as long as model a, which is about as good for this task."""
        if not self.perf:
            return False
        la, lb = self._latency(a.model.name), self._latency(b.model.name)
        return bool(la and lb and la["p50_s"] * SLOT_FACTOR < lb["p50_s"]
                    and (self._fitness(a.model.name, r) or 0) > (self._fitness(b.model.name, r) or 0) - QUALITY_GAP)

    def faster_soon(self, a, b, r, now, begun: bool) -> bool:
        """Model a is much faster than b and may take the task in a moment: leave it the last slot that they share.
        `begun`: a has started a call in this pass and may take another in the next one."""
        if r["mode"] == "interactive" or a.model.name == b.model.name or not self.much_faster(a, b, r):
            return False
        d = self.gate.check(a, r["context_tokens"], self.gate_modes(r, a, now)[0], now)
        return (begun or not d.allowed and bool(d.wait_until) and 0 < d.wait_until - now <= SOON_S) and self.static_ok(r, a)

    def _outclassed(self, r, cand, now, left: set) -> bool:
        """Step aside when another model that is free right now has clearly better results for this kind of task
        (perf.fitness). The gap needed grows with every tier up, so a larger model must earn its scarcer calls.
        When the better model is busy or out of quota this one runs: quality decides who goes first, it blocks nobody.
        `left`: other accounts that this pass has already left a task to. They start one at a time, so the next task is free."""
        if cand.model.kind != "llm" or not self.perf or self._pin(r) == cand.model.name:
            return False
        if r["mode"] == "interactive" and now - r["queued_at"] >= SLOW_GRACE_S:
            return False
        mine = self._fitness(cand.model.name, r)
        tested = mine is not None
        if mine is None:
            if explores(r["task_id"]):
                return False             # no evidence yet: some tasks try it, or it could never prove itself
            mine = UNTESTED
        for other in self._cands():
            if other.model.kind != "llm" or other.model.name == cand.model.name:
                continue
            fit = self._fitness(other.model.name, r)
            if fit is None and mine == 0:
                fit = 1.0                # untested beats never worked
            steps = max(0, TIERS[other.model.tier] - TIERS[cand.model.tier])
            # a model that mostly fails this kind, or for a normal task is known to be clearly weaker, also waits a little for
            # a good one that is only busy with another call (one without a record does not: a new kind would have one model)
            patient = (UNTESTED <= (fit or 0) and (mine < UNTESTED and r["mode"] != "interactive"
                                                   or r["mode"] == "normal" and tested and fit - mine >= PIN_GAP)
                       and now - max(r["queued_at"], r["retry_at"]) < BUSY_GRACE_S)
            # an `other` that would itself step aside for a faster model (_outpaced) is not worth waiting for
            if (fit is not None and fit - mine >= QUALITY_GAP * (1 + steps) and (patient or self.slot_free(other, r["mode"] == "idle"))
                    and self.static_ok(r, other) and not self._prefer_waits(r, other, now)
                    and self.gate.check(other, r["context_tokens"], self.gate_modes(r, other, now)[0], now).allowed
                    and not self._outpaced(r, other, now)):
                if not patient and other.account is not cand.account:
                    if other.account.name in left:
                        continue
                    left.add(other.account.name)
                return True
        return False

    def _unproven(self, r, cand, now) -> bool:
        """A task that two models already failed is not for experiments: it waits for a model with good results for this
        kind of task, when one will be free before the wait ends (PROVEN_WAIT_S, counted from its start: a model that is
        refused again and again is always free 'soon')."""
        end = max(r["queued_at"], r["retry_at"]) + PROVEN_WAIT_S.get(r["mode"], 0)
        if now >= end or not self.perf or len(json.loads(r["excluded_models"])) < 2:
            return False
        good = lambda c: (self._fitness(c.model.name, r) or 0) >= UNTESTED
        if good(cand):
            return False
        for other in self._cands():
            if other.model.name != cand.model.name and good(other) and self.static_ok(r, other):
                d = self.gate.check(other, r["context_tokens"], self.gate_modes(r, other, now)[0], now)
                if d.allowed or (d.wait_until and d.wait_until <= end):
                    return True
        return False

    # ---- observability -------------------------------------------------
    def note_wasted(self, cand, now=None):
        day = time.strftime("%Y-%m-%d", time.gmtime(self.clock() if now is None else now))
        with self._db() as c:
            c.execute("""INSERT INTO slot_stats (candidate, day, wasted_samples) VALUES (?,?,1)
                ON CONFLICT(candidate, day) DO UPDATE SET wasted_samples=wasted_samples+1""", (cand.key, day))

    def own_share(self, client_id: str, mode: str, calls: int, within: float, now: float) -> dict:
        """What a client may expect of `calls` when every client with queued model tasks, or 10 calls in the last hour, takes part."""
        with self._db() as c:
            q = {r[0]: r[1] for r in c.execute("""SELECT client_id, COUNT(*) FROM tasks INDEXED BY tasks_waiting WHERE status='queued'
                AND needs NOT LIKE '["upstream:%' GROUP BY 1""")}
            ran = {r[0]: r[1] for r in c.execute("""SELECT client_id, COUNT(*) FROM tasks WHERE started_at>?
                AND needs NOT LIKE '["upstream:%' GROUP BY 1""", (now - 3600,))}
            w = {r["client_id"]: r["weight"] or 1.0 for r in c.execute("SELECT client_id, weight FROM clients")}
            cap = c.execute("SELECT idle_per_day FROM clients WHERE client_id=?", (client_id,)).fetchone()
            day, hour = (c.execute("""SELECT COUNT(*) FROM tasks WHERE client_id=? AND status='done' AND started_at>?
                AND needs NOT LIKE '["upstream:%'""", (client_id, now - s)).fetchone()[0] for s in (86400, 3600))
        others = (set(q) | {k for k, n in ran.items() if n >= 10}) - {client_id}        # a few calls an hour take no share
        mine = w.get(client_id, 1.0)
        share = mine / (mine + sum(w.get(o, 1.0) for o in others))
        n, cap = int(calls * share), cap["idle_per_day"] if cap else None
        if mode == "idle" and cap is not None:
            n = min(n, int(cap * max(1.0, within / 86400)))
        return {"client_id": client_id, "share": round(share, 3), "within_s": within, "mode": mode, "calls": n, "queued": q.get(client_id, 0),
                "done_last_hour": hour, "done_last_24h": day, "idle_per_day": cap}

    def stats(self, client_id: str) -> dict:
        now = self.clock()
        with self._db() as c:
            groups = c.execute("""SELECT kind, min_tier, needs, COUNT(*) n, MIN(queued_at) oldest FROM tasks
                WHERE client_id=? AND status='queued' GROUP BY 1, 2, 3""", (client_id,)).fetchall()
            q = c.execute("SELECT * FROM tasks WHERE client_id=? AND status='queued' LIMIT 500", (client_id,)).fetchall()
            done = c.execute("""SELECT status, COUNT(*) n FROM tasks WHERE client_id=? AND finished_at>? GROUP BY status""",
                             (client_id, now - 86400)).fetchall()
            slots = c.execute("SELECT candidate, used, wasted_samples FROM slot_stats WHERE day=?",
                              (time.strftime("%Y-%m-%d", time.gmtime(now)),)).fetchall()
        by_kind, by_tier, by_feat = {}, {}, {}
        for g in groups:
            by_kind[g["kind"]] = by_kind.get(g["kind"], 0) + g["n"]
            by_tier[g["min_tier"]] = by_tier.get(g["min_tier"], 0) + g["n"]
            for f in json.loads(g["needs"]):
                by_feat[f] = by_feat.get(f, 0) + g["n"]
        removed = {}
        for r in q:                    # how many candidate slots the policies and exclusions take away from queued work
            for cand in self.reg.candidates(self.env):
                why = self.removed_reason(r, cand)
                if why and why != "not_capable":
                    removed[why] = removed.get(why, 0) + 1
        with self._db() as c:
            rej = c.execute("SELECT day, constraint_, n FROM rejections WHERE day>=? ORDER BY day",
                            (time.strftime("%Y-%m-%d", time.gmtime(now - 7 * 86400)),)).fetchall()
            ser = c.execute("""SELECT day, candidate, used, wasted_samples FROM slot_stats WHERE day>=?
                ORDER BY day""", (time.strftime("%Y-%m-%d", time.gmtime(now - 14 * 86400)),)).fetchall()
        rejected, series = {}, {}
        for x in rej:
            rejected.setdefault(x["day"], {})[x["constraint_"]] = x["n"]
        for x in ser:
            series.setdefault(x["day"], {})[x["candidate"]] = {"used": x["used"], "wasted_samples": x["wasted_samples"]}
        return {"queue_depth": sum(g["n"] for g in groups), "by_kind": by_kind, "by_min_tier": by_tier, "by_needed_feature": by_feat,
                "candidates_removed_for_queued_tasks": removed, "rejected_submits_by_day": rejected,
                "capacity_by_day": series,
                "oldest_waiting_s": round(now - min((g["oldest"] for g in groups), default=now)),
                "last_24h": {r["status"]: r["n"] for r in done},
                "slots_today": {r["candidate"]: {"used": r["used"], "wasted_samples": r["wasted_samples"]}
                                for r in slots},
                "note": "wasted_samples = minutes in which a model had idle capacity and no task was eligible; "
                        "candidates_removed_for_queued_tasks counts (task, candidate) pairs of at most 500 queued tasks removed by filters, "
                        "exclusions, affinity or min_quality, so an operator can see a policy starving capacity"}

    def runs(self, task_id: str) -> list:
        """What each call for this task got: at, model, outcome, tokens, seconds."""
        return [{"at": iso(x.pop("ts")), **x} for x in (self.perf.task_runs(task_id) if self.perf else [])]

    def explain(self, client_id: str, task_id: str, now=None) -> dict:
        now = self.clock() if now is None else now
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE task_id=? AND client_id=?", (task_id, client_id)).fetchone()
        if not r:
            raise TaskError(404, "not_found", "no such task")
        if r["status"] != "queued":
            return {"task_id": task_id, "status": r["status"], "summary": f"task is {r['status']}", "candidates": [],
                    "removed": [], "runs": self.runs(task_id)}
        soonest, rows, removed, held = None, [], [], []
        for cand in self.reg.candidates(self.env):
            why = self.removed_reason(r, cand)
            if why:
                if why != "not_capable":
                    removed.append({"candidate": cand.key, "provider": cand.model.provider, "reason": why})
                    if why in ("canary_failed", "probation"):
                        held.append(f"{cand.key} ({why})")
                continue
            d = self.gate.check(cand, r["context_tokens"], self.gate_modes(r, cand, now)[0], now)
            waits = d.allowed and self._prefer_waits(r, cand, now)
            rows.append({"candidate": cand.key, "tier": cand.model.tier, "can_run_now": d.allowed and not waits,
                         "reasons": d.reasons + (["waiting for the group's pinned model (affinity: prefer)"] if waits else []),
                         "retry_at": iso(r["queued_at"] + r["affinity_wait_s"]) if waits else iso(d.wait_until),
                         "source": d.source, "blocking": d.blocking,
                         "fitness": self._fitness(cand.model.name, r) if self.perf else None})
            if waits:
                soonest = min(soonest or 1e18, r["queued_at"] + r["affinity_wait_s"])
            if d.wait_until and (soonest is None or d.wait_until < soonest):
                soonest = d.wait_until
        starts = [now if x["can_run_now"] else parse_ts(x["retry_at"]) for x in rows if x["can_run_now"] or x["retry_at"]]
        out = {"task_id": task_id, "status": "queued", "candidates": rows, "removed": removed, "runs": self.runs(task_id),
               "earliest_start": iso(max(min(starts), r["not_before"] or 0, r["retry_at"] or 0)) if starts else None}
        with self._db() as c:
            capped = r["mode"] == "idle" and "upstream:" not in r["needs"] and self._idle_left(c, now).get(client_id) == 0
            cap = c.execute("SELECT idle_per_day FROM clients WHERE client_id=?", (client_id,)).fetchone()[0] if capped else None
        if capped:
            out["earliest_start"] = None
            out["summary"] = f"your own ceiling of {cap} idle tasks per day is reached (PUT /me/limits); it frees up as the last 24 hours move on"
        elif (r["not_before"] or 0) > now:
            out["summary"] = f"not_before is {iso(r['not_before'])}; these are the models it would use then"
        elif r["retry_at"] > now:
            out["summary"] = (f"backing off after a failed attempt until {iso(r['retry_at'])}; "
                              "these are the candidates it would use next")
        elif any(x["can_run_now"] for x in rows):
            out["summary"] = "a slot is free; the worker will pick it up on its next pass (or higher-priority tasks go first)"
        elif soonest:
            out["summary"] = f"no eligible model has a free slot until {iso(soonest)}"
        elif held and not rows:
            out["summary"] = f"every model this task may use has not passed its last check, so none is used until it does: {', '.join(held)}"
        else:
            out["summary"] = "no eligible model has a free slot and none has a known refill time"
        pin = self._pin(r)
        if pin and r["affinity"] in ("prefer", "require"):
            out["affinity"] = {"group": r["grp"], "mode": r["affinity"], "pinned_model": pin,
                               "pinned_model_available": not self._pin_unavailable(pin, now),
                               "prefer_wait_ends": iso(r["queued_at"] + (r["affinity_wait_s"] or 0))
                               if r["affinity"] == "prefer" else None}
        return out

    def waiting(self, client_id: str, view: dict) -> str | None:
        """One line for a client that only polls: what a task queued for WAITING_AFTER_S or longer is waiting for."""
        start = max(parse_ts(view["queued_at"]), parse_ts(view["not_before"]) or 0)
        if view["status"] != "queued" or self.clock() - start < WAITING_AFTER_S:
            return None
        if self.clock() - self._facts[0] >= SAME_FACTS_S:       # clients read hundreds of waiting tasks in a row
            self._facts = (self.clock(), {})
        now, memo = self._facts
        with self.gate.one_pass(memo):
            x = self.explain(client_id, view["task_id"], now)
        rows = [r for r in x["candidates"] if r["reasons"]]
        if x["summary"].startswith("your own ceiling") or not rows or any(r["can_run_now"] for r in x["candidates"]):
            return x["summary"]
        first = min(rows, key=lambda r: r["retry_at"] or "9")
        return f"{x['summary']}; first in line {first['candidate']}: {'; '.join(first['reasons'])}"

    def purge(self):
        now = self.clock()
        with self._db() as c:
            c.execute("UPDATE tasks SET result=NULL WHERE finished_at<? AND result IS NOT NULL", (now - RETENTION_S,))
            c.execute("UPDATE tasks SET metadata=NULL WHERE client_id='cl_custodian' AND kind='judge' AND finished_at<? AND metadata IS NOT NULL",
                      (now - JUDGED_ANSWER_S,))
            c.execute("DELETE FROM http_cache WHERE expires_at<?", (now,))
            c.execute("DELETE FROM events WHERE created_at<?", (now - RETENTION_S,))
            c.execute("DELETE FROM deliveries WHERE status!='pending' AND due_at<?", (now - RETENTION_S,))
