"""The figures behind the overview page: what the free tiers served in the last day, what is left, what needs a person.

Its own small query set instead of /quota, /models and /tasks/stats: those take seconds on the thread the matcher uses.
Holds no prompt, answer, key or secret.
"""
import json
from contextlib import closing
from pathlib import Path
from sqlite3 import connect

from . import freelist
from .quota import fixed_bounds

DAY = 86400.0
NOT_OURS = ("no_quota", "model_gone", "no_access")      # models the provider lists but does not give to our key


def _read(path: str, q: str, *a) -> list:
    with closing(connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as c:
        return c.execute(q, a).fetchall()


def _state(gate, canary, cand, now) -> dict:
    """What the model can do now on this account: ready, or why not and until when."""
    until, why = gate.held_until(cand, now), gate.held_reason(cand, now)
    blocked = canary.blocked(cand)
    if until or blocked:
        return {"state": "held" if until else blocked, "reason": why, "until": until}
    pace = gate.pacer.state(cand.key, now)
    if (pace.get("cooldown_until") or 0) > now:
        return {"state": "held", "reason": pace.get("reason"), "until": pace["cooldown_until"]}
    for rule, scope in gate._rules(cand):
        st = gate._state(cand, rule, scope, now)
        if rule.window_s >= 3600 and st["remaining"] < 1:
            return {"state": "used_up", "reason": None, "until": st["next_refill"]}
    return {"state": "ready", "reason": None, "until": None}


def _allowance(gate, cands, calls: int, now) -> dict | None:
    """The account's largest window, requests first. A limit per minute or hour counts as what it allows in a day."""
    seen = {}
    for c in cands:
        for rule, scope in gate._rules(c):
            seen.setdefault((rule, scope), c)
    rules = [r for r, _ in seen if r.mode != "interval"]
    if not rules:
        return None
    unit = "requests" if any(r.unit == "requests" and r.window_s >= DAY for r in rules) else max(rules, key=lambda r: r.window_s).unit
    top = max((r for r in rules if r.unit == unit), key=lambda r: r.window_s)
    if top.window_s < DAY:
        return {"unit": unit, "used": calls, "limit": top.amount * DAY / top.window_s, "per_s": DAY, "resets_at": None,
                "rate": {"amount": top.amount, "per_s": top.window_s}}
    same = [(r, s, c) for (r, s), c in seen.items() if r.unit == unit and r.window_s == top.window_s]
    same = [x for x in same if x[1] is None] or same       # a model's limit is a part of its account's
    states = [gate._state(c, r, s, now) for r, s, c in same]
    return {"unit": unit, "used": sum(s["used"] for s in states), "limit": sum(r.amount for r, _, _ in same), "per_s": top.window_s,
            "resets_at": min((s["next_reset"] for s in states if s.get("next_reset")), default=None), "rate": None}


LEADS = json.loads((Path(__file__).parent.parent / "config" / "leads.json").read_text())


def _claim(account, claims: dict, now) -> dict | None:
    """What a person must claim on the provider's site each day, and whether that is still to be done since the last reset."""
    if not account.claim:
        return None
    since = fixed_bounds(next(r for r in account.rules if r.mode == "fixed"), now)[0]
    return {**account.claim, "since": since, "due": claims.get(account.name, 0) < since}


def _unused(custodian, providers) -> list:
    """Free providers from the public lists that have no account here, one row per name: what we want first, what we tried last."""
    st, out = custodian.st, {}
    new = {n for r in st["history"][:1] for k in ("public_list", "tested_list") for n in (r.get(k) or {}).get("new", [])}
    for source in ("public_list", "tested_list"):
        for name, x in st[source].items():
            if freelist.used(name, x, providers) or not str(x["url"]).startswith("https://"):
                continue
            row = out.setdefault(name.lower(), {"name": name, "url": x["url"], "limits": "", "models": "", "answered": None, "no_key": False,
                                                "new": name in new})
            row.update(limits=row["limits"] or x["limits"], models=row["models"] or x["models"],
                       answered=x.get("answered") or row["answered"], no_key=row["no_key"] or x["no_key"])
    judged = {n.lower(): (i, verdict, why) for verdict in ("wanted", "tried") for i, (n, why) in enumerate(LEADS[verdict].items())}
    for key, row in out.items():
        _, row["verdict"], row["why"] = judged.get(key, (0, None, None))
    group = {"wanted": 0, None: 1, "tried": 2}
    return [out[k] for k in sorted(out, key=lambda k: (group[out[k]["verdict"]], judged.get(k, (0,))[0], not out[k]["new"], k))]


def build(store, gate, perf, worker, now: float) -> dict:
    since = now - DAY
    hours, tokens = {}, {}
    for account, ago, n, tok in _read(gate.db_path, """SELECT account, CAST((? - ts) / 3600 AS INT), COUNT(*), SUM(tokens) FROM usage
            WHERE ts > ? AND ts <= ? GROUP BY 1, 2""", now, since, now):
        hours.setdefault(account, [0] * 24)[23 - min(ago, 23)] += n
        tokens[account] = tokens.get(account, 0) + tok
    runs = {m: (n, ok, lat, score) for m, n, ok, lat, score in _read(perf.db_path, """SELECT model, COUNT(*),
            SUM(outcome IN ('ok', 'truncated')), AVG(CASE WHEN outcome IN ('ok', 'truncated') THEN latency_s END), AVG(score)
            FROM runs WHERE ts > ? GROUP BY 1""", since)}
    claims = dict(_read(gate.db_path, "SELECT account, ts FROM claims"))
    custodian, reg = worker.custodian, gate.reg
    accounts, models = [], {}       # the ledger of runs knows the model and not the account: one row per model
    with gate.one_pass():
        by_account = {}
        for c in reg.candidates(gate.env):
            by_account.setdefault(c.account.name, []).append(c)
        for name, cands in by_account.items():
            calls, states = sum(hours.get(name, ())), [_state(gate, store.canary, c, now) for c in cands]
            ours = [(c, s) for c, s in zip(cands, states) if s["reason"] not in NOT_OURS]
            ready = sum(s["state"] == "ready" for _, s in ours)
            accounts.append({"account": name, "service": name.startswith("up:"), "models": len(ours), "ready": ready,
                             "key_refused": bool(ours) and all(s["reason"] == "auth" for _, s in ours),
                             "next_try": None if ready else min((s["until"] for _, s in ours if s["until"]), default=None),
                             "calls": calls, "tokens": tokens.get(name, 0), "hours": hours.get(name, [0] * 24),
                             "allowance": _allowance(gate, [c for c, _ in ours], calls, now),
                             "claim": _claim(cands[0].account, claims, now)})
            if not name.startswith("up:"):
                for c, s in zip(cands, states):
                    n, ok, lat, score = runs.get(c.model.name, (0, 0, None, None))
                    models.setdefault(c.model.name, {
                        "model": c.model.name, "tier": c.model.tier, "context": c.model.context_window, "images": "vision" in c.model.features,
                        "calls": n, "answered": ok, "seconds": lat, "score": score, "on": []})["on"].append({"account": name, **s})
    names = dict(_read(store.db_path, "SELECT client_id, name FROM clients"))
    clients = {}
    for cid, status, n, oldest in _read(store.db_path, """SELECT client_id, status, COUNT(*), MIN(queued_at) FROM tasks
            WHERE status IN ('queued', 'running') GROUP BY 1, 2"""):
        clients.setdefault(cid, {})[status] = n
        if status == "queued":
            clients[cid]["oldest_s"] = now - oldest
    for cid, status, n in _read(store.db_path, "SELECT client_id, status, COUNT(*) FROM tasks WHERE finished_at > ? GROUP BY 1, 2", since):
        clients.setdefault(cid, {})[status] = n
    failures = {}
    for cid, status, err in _read(store.db_path, """SELECT client_id, status, error FROM tasks
            WHERE finished_at > ? AND status IN ('failed', 'expired')""", since):
        code = json.loads(err or "{}").get("code") or status
        failures[(cid, code)] = failures.get((cid, code), 0) + 1
    return {"at": now, "problem": worker.problem(), "accounts": sorted(accounts, key=lambda a: -a["calls"]),
            "models": sorted(models.values(), key=lambda m: -m["calls"]),
            "clients": sorted(({"client": names.get(c, c), **{k: v.get(k, 0) for k in ("queued", "running", "done", "failed", "expired", "cancelled")},
                                "oldest_s": v.get("oldest_s")} for c, v in clients.items()), key=lambda c: -c["done"]),
            "failures": [{"client": names.get(c, c), "code": code, "count": n} for (c, code), n in failures.items()],
            "unused": _unused(custodian, reg.providers) if custodian else [],
            "lists_read_at": custodian.st["last_run"] or None if custodian else None}
