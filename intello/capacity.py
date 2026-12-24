"""Capacity forecast: how many calls the free tiers can serve in the next N seconds, how many of those are already
spoken for by queued work, and how many are free.

Per candidate (model on one account) the forecast takes every request limit and every token limit from the quota
gate's own state (rolling windows give units back as they leave the window, fixed windows refill at their reset time,
intervals tick), converts token limits to calls with `tokens_per_call`, and takes the smallest. Account-wide limits are
shared by the account's models, so they cap the sum. A hold, the adaptive pacer's safe interval and the one-call-at-
a-time rule (with the model's recent p50 latency) cap it further.

Queued work is then assigned the way the matcher assigns it, cheapest sufficient model first, so `committed` is
what the queue will in practice consume and `free` what a new batch can plan on. It is an estimate: it assumes one
call per task and does not predict new submissions.
"""
import time

TIERS = ("lite", "medium", "large")


def _rule_calls(rule, st, within, tpc, now):
    end = now + within
    A, W = rule.amount, rule.window_s
    per = (lambda x: x) if rule.unit == "requests" else (lambda x: x / max(tpc, 1))
    if rule.mode == "interval":
        nxt = now if st["remaining"] > 0 else (st["next_refill"] or now)
        return 0.0 if nxt > end else 1.0 + int((end - nxt) / W)
    rem = max(0.0, st["remaining"])
    if rule.mode == "fixed":
        nr = st.get("next_reset") or end + 1
        return per(rem + (0 if nr > end else (1 + int((end - nr) / W)) * A))
    freed = sum(u for ts, u in st["rows"] if ts + W <= end)        # rolling: old use leaves the window
    return per(rem + freed + A * max(0.0, within - W) / W)


def candidate_calls(gate, perf, cand, within, tpc, now):
    """(model-level calls, account-level cap or None, what limits it)."""
    model_calls, acct_calls, why = None, None, None
    for rule, scope in gate._rules(cand):
        n = _rule_calls(rule, gate._state(cand, rule, scope, now), within, tpc, now)
        label = f"{rule.unit}/{rule.mode}"
        if scope is None:
            if acct_calls is None or n < acct_calls:
                acct_calls = n
        elif model_calls is None or n < model_calls:
            model_calls, why = n, label
    if model_calls is None:
        model_calls = float("inf")
    held = gate.held_until(cand, now)
    if held and held >= now + within:
        return 0.0, acct_calls, f"held ({gate.held_reason(cand, now)})"
    ps = gate.pacer.state(cand.key, now)
    if ps.get("safe_interval_s"):
        cap = within / ps["safe_interval_s"] + 1
        if cap < model_calls:
            model_calls, why = cap, "pacing (adaptive back-off)"
    lat = perf.latency(cand.model.name) if perf else None
    serial = within / max((lat or {}).get("p50_s") or 5.0, 0.2) * cand.account.max_concurrency
    if serial < model_calls:
        model_calls, why = serial, "one call at a time (latency)"
    return model_calls, acct_calls, why


def forecast(store, gate, perf, within: float, tpc: int = 1500, now: float | None = None) -> dict:
    now = store.clock() if now is None else now
    cands = store.reg.candidates(store.env)
    cap, acct_cap, limit = {}, {}, {}
    for c in cands:
        mc, ac, why = candidate_calls(gate, perf, c, within, tpc, now)
        cap[c.key], limit[c.key] = (int(mc) if mc != float("inf") else None), why
        if ac is not None:
            acct_cap[c.account.name] = min(acct_cap.get(c.account.name, ac), ac)
    # an account's models share the account-wide limits: they cap the sum
    acct_sum = {}
    for c in cands:
        acct_sum[c.account.name] = acct_sum.get(c.account.name, 0) + (cap[c.key] if cap[c.key] is not None else 10 ** 9)
    acct_left = {a: int(min(acct_cap.get(a, 10 ** 9), s)) for a, s in acct_sum.items()}
    left = {k: (v if v is not None else 10 ** 9) for k, v in cap.items()}
    committed = {c.key: 0 for c in cands}
    uncovered = beyond = 0
    with store._db() as c:                                       # includes tasks that become due inside the horizon
        queued = c.execute("""SELECT * FROM tasks WHERE status='queued' AND (expires_at IS NULL OR expires_at>?)
            ORDER BY priority DESC, queued_at LIMIT 5000""", (now,)).fetchall()
    for r in queued:
        if (r["not_before"] or 0) > now + within:
            beyond += 1
            continue
        for c in sorted(cands, key=lambda c: TIERS.index(c.model.tier)):
            if left[c.key] > 0 and acct_left[c.account.name] > 0 and store.static_ok(r, c):
                left[c.key] -= 1
                acct_left[c.account.name] -= 1
                committed[c.key] += 1
                break
        else:
            uncovered += 1
    by_model, by_tier = {}, {t: {"calls": 0, "committed": 0, "free": 0} for t in TIERS}
    for c in cands:
        n = cap[c.key] if cap[c.key] is not None else None
        # free = what the candidate could still serve, also limited by what is left of its account's shared budget
        free = max(0, min(left[c.key], acct_left[c.account.name]))
        m = by_model.setdefault(c.model.name, {"tier": c.model.tier, "provider": c.model.provider, "calls": 0,
                                               "committed": 0, "free": 0, "limited_by": [], "accounts": []})
        calls = min(n if n is not None else 10 ** 9, acct_cap.get(c.account.name, 10 ** 9))
        m["calls"] += calls
        m["committed"] += committed[c.key]
        m["free"] += min(free, max(0, calls - committed[c.key]))
        if limit[c.key]:
            m["limited_by"].append(limit[c.key])
        m["accounts"].append(c.account.name)
    for m in by_model.values():
        m["limited_by"] = sorted(set(m["limited_by"]))
        for k in ("calls", "committed", "free"):
            by_tier[m["tier"]][k] += m[k]
    tot = {k: sum(v[k] for v in by_tier.values()) for k in ("calls", "committed", "free")}
    return {"computed_at": now, "within_s": within, "tokens_per_call_assumed": tpc,
            "totals": {**tot, "queued_not_covered": uncovered, "queued_due_after_horizon": beyond},
            "by_tier": by_tier, "by_model": by_model,
            "notes": ["calls = what the limits allow in the horizon (the smallest of request and token limits); "
                      "committed = queued work, assigned cheapest-sufficient-model first; free = calls - committed, "
                      "also limited by what is left of an account's shared budget",
                      "committed counts all clients, so two clients planning on `free` do not double-count the slack",
                      "estimate only: one call per task, no new submissions, no retries; idle mode spends what "
                      "interactive and normal work leaves, so `free` is an upper bound for idle backfills"]}
