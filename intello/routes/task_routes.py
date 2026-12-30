"""/api/v1 — background task queue, quota and model registry.

Trust model: Intello serves the LAN and trusts requests by default. A client names itself with
`X-Intello-Client: <name>` (auto-registered on first use). Set INTELLO_TASK_AUTH=key to require
`Authorization: Bearer ik_...` keys issued by POST /api/v1/admin/clients; a key, when sent, is
always checked.
"""
import asyncio
import os

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from intello.registry import TIERS, Candidate
from intello.tasks import TaskError, TaskStore, iso

router = APIRouter(prefix="/api/v1")
state: dict = {}
OVERVIEW_S = 30.0
AUTH_MODE = lambda: os.environ.get("INTELLO_TASK_AUTH", "trust")


def _store() -> TaskStore:
    return state["store"]


def _client(request: Request) -> dict:
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer ik_"):
        c = _store().auth(auth[7:])
        if not c:
            raise TaskError(401, "unauthorized", "unknown or disabled client key")
        return c
    if AUTH_MODE() == "key":
        raise TaskError(401, "unauthorized", "a client key is required (Authorization: Bearer ik_...)")
    return _store().ensure_client(request.headers.get("x-intello-client", "default"))


async def _json(request: Request):
    try:
        return await request.json()
    except ValueError:
        raise TaskError(400, "invalid_json", "request body is not valid JSON")


@router.post("/tasks", status_code=202)
async def submit(request: Request):
    task = await _json(request)
    if request.headers.get("X-Intello-Inline-Only") and isinstance(task, dict) and (
            (isinstance(task.get("input"), dict) and task["input"].get("ref")) or task.get("callback") or task.get("upstream")):
        # set by a proxy in front of a client outside the LAN, which must not reach LAN addresses through Lintello
        raise TaskError(403, "inline_only", "input.ref, callback and upstream are not available over this connection")
    status, body = _store().submit(_client(request), task)
    state["worker"].wake.set()
    return JSONResponse(body, status_code=status)


@router.post("/tasks/validate")
async def validate(request: Request):
    """Dry run: validates the task and shows how it would be matched, without queuing it."""
    return _store().validate(_client(request), await _json(request))


@router.post("/tasks/test-callback")
async def test_callback(request: Request):
    """Send one signed sample delivery to {"url": ...} so you can check your signature code."""
    from intello import netsafe
    url = (await _json(request)).get("url", "")
    try:
        return await state["worker"].test_delivery(_client(request), url)
    except netsafe.UnsafeURL as e:
        raise TaskError(422, "callback_url_unsafe", str(e))


@router.get("/ping")
async def ping(request: Request):
    c, missing = _client(request), state["registry"].missing_keys(state["gate"].env)
    problem = state["worker"].problem()
    return {"ok": not problem, **({"problem": problem} if problem else {}), "service": "intello-tasks", "time": _store().clock(), "client_id": c["client_id"],
            "auth_mode": AUTH_MODE(), "models": len(state["registry"].models),
            "upstreams": sorted(set(state["registry"].upstreams) - set(missing)), "upstreams_missing_key": missing}


@router.post("/tasks/batch")
async def submit_batch(request: Request):
    items = (await _json(request)).get("tasks")
    if not isinstance(items, list):
        raise TaskError(422, "invalid_task", "body must be {\"tasks\": [...]}")
    out = _store().submit_batch(_client(request), items)
    state["worker"].wake.set()
    return {"results": out}


@router.get("/tasks/events")
async def events(request: Request, since: str = "0", wait: float = 0, limit: int = 100):
    """Pull feed. Pass back the returned cursor; long-polls up to `wait` seconds (max 30). since=latest: only the cursor to go on from."""
    c = _client(request)
    if since == "latest":
        return {"events": [], "cursor": str(_store().last_event(c["client_id"]))}
    try:
        cursor = int(since or 0)
    except ValueError:
        raise TaskError(422, "invalid_cursor", "since must be a cursor returned by this endpoint")
    deadline = _store().clock() + min(max(wait, 0), 30)
    while True:
        out = _store().events_since(c["client_id"], cursor, limit)
        if out["events"] or _store().clock() >= deadline:
            return JSONResponse(out)               # plain JSON already: FastAPI's own conversion took most of the time
        if state["worker"].paused():               # a restart is near: end the poll properly instead of being cut off
            await asyncio.sleep(0.5)
            return out
        await asyncio.sleep(0.5)


@router.get("/tasks/stats")
async def stats(request: Request):
    return _store().stats(_client(request)["client_id"])


@router.post("/tasks/ack")
async def ack_bulk(request: Request):
    ids = (await _json(request)).get("task_ids")
    if not isinstance(ids, list):
        raise TaskError(422, "invalid_task", "body must be {\"task_ids\": [...]}")
    return {"acked": _store().ack(_client(request)["client_id"], ids)}


@router.get("/tasks")
async def list_tasks(request: Request, status: str = None, kind: str = None, since: str = None, limit: int = 100,
                     group: str = None):
    out = {"tasks": _store().list(_client(request)["client_id"], status, kind, since, limit, group)}
    if group:
        out["group"] = _store().group_info(_client(request)["client_id"], group)
    return out


@router.get("/answers")
async def answers(request: Request, kind: str = None, key: str = None, below: float = None, since: str = None,
                  before: int = None, limit: int = 100):
    """Your answered tasks without their text: which model answered and the score you gave, also after an ack or a replace."""
    try:
        return _store().answers(_client(request)["client_id"], kind, key, below, since, before, limit)
    except ValueError:
        raise TaskError(422, "invalid_task", "since must be an ISO-8601 time")


@router.get("/groups/{group}")
async def get_group(group: str, request: Request):
    """The model a group is pinned to (affinity), whether it is available, and which models served its tasks."""
    return _store().group_info(_client(request)["client_id"], group)


@router.put("/groups/{group}")
async def pin_group(group: str, request: Request):
    """Start or restart a group on a chosen model: {"model": "name"}. Later tasks with affinity follow it."""
    b = await _json(request)
    if not isinstance(b.get("model"), str):
        raise TaskError(422, "invalid_task", "model is required")
    _store().pin_group(_client(request)["client_id"], group, b["model"])
    return _store().group_info(_client(request)["client_id"], group)


@router.delete("/groups/{group}")
async def unpin_group(group: str, request: Request):
    """Forget the pin; the next task of the group that runs pins whatever model serves it."""
    _store().unpin_group(_client(request)["client_id"], group)
    return _store().group_info(_client(request)["client_id"], group)


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, request: Request):
    c = _client(request)
    t = _store().get(c["client_id"], task_id)
    if not t:
        raise TaskError(404, "not_found", "no such task")
    if t["status"] == "failed":
        return {**t, "runs": _store().runs(task_id)}
    why = _store().waiting(c["client_id"], t)
    return {**t, "waiting": why} if why else t


@router.get("/tasks/{task_id}/content")
async def get_content(task_id: str, request: Request):
    """The raw bytes of a binary upstream answer (e.g. a cover image)."""
    got = _store().content(_client(request)["client_id"], task_id)
    if not got:
        raise TaskError(404, "not_found", "no binary content for this task")
    # third-party bytes: never let a browser run them on this origin
    return Response(got[0], media_type=got[1], headers={"X-Content-Type-Options": "nosniff",
                                                        "Content-Disposition": "attachment"})


@router.get("/tasks/{task_id}/explain")
async def explain(task_id: str, request: Request):
    return _store().explain(_client(request)["client_id"], task_id)


@router.patch("/tasks/{task_id}")
async def patch(task_id: str, request: Request):
    return _store().patch(_client(request)["client_id"], task_id, await _json(request))


@router.delete("/tasks/{task_id}")
async def cancel(task_id: str, request: Request):
    return _store().cancel(_client(request)["client_id"], task_id)


@router.post("/tasks/{task_id}/ack")
async def ack(task_id: str, request: Request):
    if not _store().ack(_client(request)["client_id"], [task_id]):
        raise TaskError(409, "not_final", "task not found or not finished")
    return {"acked": 1}


@router.get("/overview")
async def overview():
    """What the page at / shows: calls, allowances and state per provider, project and model. Read at most every 30 s."""
    from intello import overview as ov
    now, last = state["gate"].clock(), state.get("overview")
    if not last or not 0 <= now - last["at"] < OVERVIEW_S:
        last = state["overview"] = ov.build(state["store"], state["gate"], state["perf"], state["worker"], now)
    return last


@router.get("/quota")
async def quota():
    return {"models": state["gate"].snapshot()}


_CAP_CACHE: dict = {}
CAP_TTL_S = 45


@router.get("/capacity")
async def capacity(request: Request, within: float = 3600, tokens_per_call: int = 1500, data: str = "any",
                   mode: str = "idle", kind: str = None, min_tier: str = "lite"):
    """How many calls the free tiers can serve in the next `within` seconds (default 1 h, max 7 days), per tier and
    per model, split into `committed` (spoken for by queued work, all clients) and `free`. `data=no_training`
    counts only what a task with that data policy may use; `mode` (default idle, as for tasks) leaves out what that mode must keep free, `kind` the
    models that never gave a usable answer for it, `min_tier` the smaller models. `you` is the calling client's expected part. Cached for 45 s;
    `computed_at` says how fresh it is, so there is no point polling faster."""
    from .. import capacity as cap
    if not 60 <= within <= 7 * 86400:
        raise TaskError(422, "invalid_task", "within must be 60 to 604800 seconds")
    if not 1 <= tokens_per_call <= 2_000_000:
        raise TaskError(422, "invalid_task", "tokens_per_call must be 1 to 2000000")
    if data not in ("any", "no_training"):
        raise TaskError(422, "invalid_task", "data must be any or no_training")
    if mode not in ("interactive", "normal", "idle"):
        raise TaskError(422, "invalid_task", "mode must be interactive, normal or idle")
    if min_tier not in TIERS:
        raise TaskError(422, "invalid_task", f"min_tier must be one of {list(TIERS)}")
    st, cid = _store(), _client(request)["client_id"]
    key = (id(st), round(within), tokens_per_call, data, mode, kind, min_tier, cid)
    hit = _CAP_CACHE.get(key)
    if not hit or st.clock() - hit["computed_at"] >= CAP_TTL_S:
        hit = _CAP_CACHE[key] = cap.forecast(st, state["gate"], state["perf"], within, tokens_per_call, data=data,
                                              mode=mode, kind=kind, client_id=cid, min_tier=min_tier)
    return {**hit, "computed_at": iso(hit["computed_at"]), "age_s": round(st.clock() - hit["computed_at"], 1),
            "cache_ttl_s": CAP_TTL_S}


@router.get("/models")
async def models(needs: str = "", min_tier: str = "lite", context_tokens: int = 0, available: bool = False):
    """Every model with its declared and learned capabilities, live quota and key availability.

    Filters (all optional): needs=vision,json  min_tier=medium  context_tokens=60000  available=true
    `effective_context` is what the model has actually handled (perf ledger); `declared_context` is
    the provider's number. `fits` says whether the model could take a task with those requirements."""
    reg, gate, perf = state["registry"], state["gate"], state["perf"]
    env = gate.env
    if min_tier not in TIERS:
        raise TaskError(422, "invalid_task", f"min_tier must be one of {sorted(TIERS, key=TIERS.get)}")
    want = [n for n in needs.split(",") if n]
    snaps = {}
    for s_ in gate.snapshot():
        snaps.setdefault(s_["model"], []).append(s_)
    out = []
    for m in reg.models.values():
        rep = perf.report(m.name)
        bands = rep["bands"]
        n = sum(b["n"] for b in bands)
        accts = []
        for an in m.accounts:
            a = reg.accounts[an]
            snap = next((x for x in snaps.get(m.name, []) if x["account"] == an), None)
            accts.append({"account": an, "has_key": bool(a.api_key(env)) or a.key_optional,
                          "held_until": snap["held_until"] if snap else None,
                          "held_reason": snap["held_reason"] if snap else None,
                          "max_concurrency": a.max_concurrency,
                          "canary": _store().canary.state(Candidate(m, a)),
                          "pacing": snap["pacing"] if snap else None,
                          "quota": snap["rules"] if snap else None})
        has_key = any(a["has_key"] for a in accts)
        fits = (set(want) <= m.features and TIERS[m.tier] >= TIERS[min_tier]
                and (context_tokens or 0) <= rep["effective_context"])
        if available and not has_key:
            continue
        out.append({
            "name": m.name, "kind": m.kind, "provider": m.provider, "model_id": m.model_id, "tier": m.tier,
            "features": sorted(m.features), "declared_context": m.context_window,
            "effective_context": rep["effective_context"], "learned_ceiling": rep["learned_ceiling"],
            "max_output_tokens": m.max_output_tokens, "paid": m.paid,
            "cost_per_1k_input": m.cost_in, "cost_per_1k_output": m.cost_out,
            "available": has_key, "accounts": accts,
            "observed": {"runs": n, "confidence": rep["confidence"], "by_kind": rep["by_kind"],
                         "success_rate": round(sum(b["success_rate"] * b["n"] for b in bands) / n, 3) if n else None,
                         "latency_degrades_from": rep["latency_degrades_from"]},
            "fits": fits and has_key})
    return {"count": len(out), "models": out}


@router.get("/models/changes")
async def model_changes():
    """What the daily custodian found: models added on probation, dropped, no longer free, no longer listed."""
    c = state["worker"].custodian
    if not c:
        raise TaskError(404, "not_found", "the custodian is not running")
    return c.report()


@router.post("/admin/custodian/run")
async def run_custodian():
    """Review the providers' model lists now instead of waiting for the daily run."""
    c = state["worker"].custodian
    if not c:
        raise TaskError(404, "not_found", "the custodian is not running")
    return await c.run()


@router.get("/models/judged")
async def judged(request: Request, kind: str = None, model: str = None, limit: int = 100):
    """The judge's marks of your own answers, one by one, newest first."""
    return {"marks": state["worker"].judge.marks(_client(request)["client_id"], kind, model, max(1, min(limit, 500)))}


@router.get("/models/performance")
async def performance(model: str = None, kind: str = None):
    """Learned behaviour per model: success and latency by input size, and the learned context ceiling.
    With kind=..., quality for that task kind: mean client score with the number of scored runs behind it."""
    perf, reg = state["perf"], state["registry"]
    names = [model] if model else list(reg.models)
    if model and model not in reg.models:
        raise TaskError(404, "not_found", "unknown model")
    rows = [perf.report(n) if model else {k: v for k, v in perf.report(n).items() if k != "bands"} for n in names]
    if kind:
        for r in rows:
            bk = r["by_kind"].get(kind) or {}
            r["quality"] = {"kind": kind, "avg_score": bk.get("avg_score"), "samples": bk.get("scored_runs", 0),
                            "runs": bk.get("runs", 0), "success_rate": bk.get("success_rate"),
                            "enough_for_min_quality": bk.get("scored_runs", 0) >= 5}
        rows = [r for r in rows if r["quality"]["runs"]] or rows
    return {"models": rows}


@router.post("/tasks/{task_id}/feedback")
async def feedback(task_id: str, request: Request):
    """Optional quality signal, {"score": 0..1}; below 0.5 counts as a failure at that input size and drops the
    answer from the client's result cache."""
    c = _client(request)
    # a task that was replaced is gone, but its run still takes a score
    if not _store().get(c["client_id"], task_id) and (_store().row(task_id) or not state["perf"].task_runs(task_id)):
        raise TaskError(404, "not_found", "no such task")
    try:
        score = float((await _json(request))["score"])
        if not 0 <= score <= 1:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise TaskError(422, "invalid_task", "score must be a number between 0 and 1")
    if score < 0.5:
        _store().drop_cached(c["client_id"], [task_id])
    return {"runs_updated": state["perf"].feedback(task_id, score)}


@router.get("/me")
async def me(request: Request):
    """The caller's identity and the secret used to sign its callbacks."""
    c = _client(request)
    return {"client_id": c["client_id"], "name": c["name"], "callback_secret": c["callback_secret"],
            "policy": _store().client_policy(c), "limits": {"idle_per_day": c.get("idle_per_day")}}


@router.put("/me/limits")
async def my_limits(request: Request):
    """The caller's own ceiling for background work: {"idle_per_day": 2000}, or null for none."""
    return _store().set_limits(_client(request)["client_id"], await _json(request))


@router.post("/admin/clients")
async def create_client(request: Request):
    b = await _json(request)
    if not b.get("name"):
        raise TaskError(422, "invalid_task", "name is required")
    return _store().create_client(b["name"], float(b.get("weight", 1.0)), b.get("daily_cap"), b.get("policy"))


@router.put("/admin/clients/{client_id}/policy")
async def set_policy(client_id: str, request: Request):
    """Per-client default {providers, exclude_providers, models, data}; a task may narrow it, never widen it."""
    out = _store().set_policy(client_id, await _json(request))
    if out is None:
        raise TaskError(404, "not_found", "no such client")
    return {"client_id": client_id, "policy": out}


@router.delete("/admin/holds/{account}")
async def release_hold(account: str, model: str = None):
    """Lift the holds of an account, or of one model on it, e.g. after topping up credit or replacing a key."""
    if account not in state["registry"].accounts:
        raise TaskError(404, "not_found", "no such account")
    state.pop("overview", None)
    return {"account": account, "model": model, "released": state["gate"].release(account, model)}


@router.post("/admin/claims/{account}")
async def claimed(account: str):
    """A person has claimed the day's allowance on the provider's site: the overview page stops asking until the next reset."""
    a = state["registry"].accounts.get(account)
    if not (a and a.claim):
        raise TaskError(404, "not_found", "no such account, or its allowance needs no claim")
    state["gate"].claimed(account)
    state.pop("overview", None)
    return {"account": account, "claimed": True}


@router.post("/admin/clients/{client_id}/rotate-{what}")
async def rotate(client_id: str, what: str):
    if what not in ("key", "secret"):
        raise TaskError(404, "not_found", "rotate-key or rotate-secret")
    out = _store().rotate(client_id, what)
    if not out:
        raise TaskError(404, "not_found", "no such client")
    return out


def install(app, store, gate, worker, registry, perf, start_worker=True):
    state.update(store=store, gate=gate, worker=worker, registry=registry, perf=perf, overview=None)

    @app.exception_handler(TaskError)
    async def _task_error(_, exc: TaskError):
        return JSONResponse(exc.body, status_code=exc.status)

    app.include_router(router)
    if start_worker:
        @app.on_event("startup")
        async def _start():
            asyncio.create_task(worker.run_forever())
