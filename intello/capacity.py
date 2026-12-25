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
from intello.quota import UNUSABLE

TIERS = ("lite", "medium", "large")


def _kept(gate, cand, rule, scope, mode, now) -> float:
    """The share of a limit that work in this mode must leave free (quota.Gate.check)."""
    if mode == "interactive" or (mode == "normal" and rule.unit == "tokens"):
        return 0.0
    return gate._idle_threshold(cand, rule, scope, now) if mode == "idle" and rule.mode == "rolling" else gate.reserve_share(rule)


def _rule_calls(rule, st, within, tpc, now, kept=0.0):
    end = now + within
    A, W = rule.amount, rule.window_s
    per = (lambda x: x) if rule.unit == "requests" else (lambda x: x / max(tpc, 1e-6))
    if rule.mode == "interval":
        nxt = now if st["remaining"] > 0 else (st["next_refill"] or now)
        return 0.0 if nxt > end else 1.0 + int((end - nxt) / W * (1 - kept))
    if rule.mode == "fixed":             # the reserve shrinks with the time left in the window (Gate._reserved)
        rem = max(0.0, st["remaining"] - kept * A * max(0.0, min(1.0, ((st.get("next_reset") or end) - now) / W)))
    else:
        rem = max(0.0, st["remaining"]) - kept * A
    if rule.mode == "fixed":
        nr = st.get("next_reset") or end + 1
        return per(rem + (0 if nr > end else (1 + int((end - nr) / W)) * A * (1 - kept)))
    if st.get("rate"):                                             # leaky bucket: refills evenly
        return per(max(0.0, rem + st["rate"] * within))
    freed = sum(u for ts, u in st["rows"] if ts + W <= end)        # rolling: old use leaves the window
    return per(max(0.0, rem + freed) + A * (1 - kept) * max(0.0, within - W) / W)


def _p50(perf, cand) -> float:
    guess = 5.0 if cand.model.kind == "llm" else 1.0
    return max(((perf.latency(cand.model.name) if perf else None) or {}).get("p50_s") or guess, 0.2)


def _credit_calls(gate, cand, within, tpc, now, mode="interactive"):
    """Calls the account's credits buy if all go to this model, or None without such a limit."""
    return min((_rule_calls(r, gate._state(cand, r, s, now), within, cand.credits(tpc), now, _kept(gate, cand, r, s, mode, now))
                for r, s in gate._rules(cand) if r.unit == "credits"), default=None)


def candidate_calls(gate, perf, cand, within, tpc, now, blocked=None, mode="interactive"):
    """(model-level calls, account-level cap or None, what limits it)."""
    model_calls, acct_calls, why = None, None, None
    held, reason = gate.held_until(cand, now), gate.held_reason(cand, now)
    for rule, scope in gate._rules(cand):
        if rule.unit == "credits":            # a price per model: see _credit_calls
            continue
        st = gate._state(cand, rule, scope, now)
        if held and rule.mode == "fixed" and st["next_reset"] <= held + 60:      # refused until the reset: nothing is left, whatever we counted
            st = {**st, "remaining": 0}
        n = _rule_calls(rule, st, within, tpc, now, _kept(gate, cand, rule, scope, mode, now))
        label = f"{rule.unit}/{rule.mode}"
        if scope is None:
            if acct_calls is None or n < acct_calls:
                acct_calls = n
        elif model_calls is None or n < model_calls:
            model_calls, why = n, label
    if model_calls is None:
        model_calls = float("inf")
    # a rejected key or a retired model is retried when its hold lapses and parked again, so it counts for nothing
    if held and (held >= now + within or reason in UNUSABLE):
        return 0.0, acct_calls, f"held ({reason})"
    if blocked:
        return 0.0, acct_calls, blocked
    ps = gate.pacer.state(cand.key, now)
    if ps.get("safe_interval_s"):
        cap = within / ps["safe_interval_s"] + 1
        if cap < model_calls:
            model_calls, why = cap, "pacing (adaptive back-off)"
    paid = _credit_calls(gate, cand, within, tpc, now, mode)
    if paid is not None and paid < model_calls:
        model_calls, why = paid, "credits"
    lat = perf.latency(cand.model.name) if perf else None
    serial = within / _p50(perf, cand) * (cand.account.idle_slots if mode == "idle" else cand.account.max_concurrency)
    if serial < model_calls:
        model_calls, why = serial, ("one call at a time (measured latency)" if lat
                                    else "one call at a time (latency unknown, assumed)")
    return model_calls, acct_calls, why


def forecast(store, gate, perf, within: float, tpc: int = 1500, now: float | None = None, data: str = "any",
             mode: str = "interactive", kind: str | None = None, client_id: str | None = None,
             min_tier: str = "lite") -> dict:
    """`data="no_training"` reports only the providers such a task may use; queued work is still assigned over all.
    `mode` leaves out what that mode must keep free, `kind` the models that never gave a usable answer for it, `min_tier`
    the smaller models, and `client_id` adds `you`: that client's part when the calls are shared by weight."""
    now = store.clock() if now is None else now
    cands = store.reg.candidates(store.env)
    http = {c.account.name for c in cands if c.model.kind == "http"}
    cap, acct_cap, limit = {}, {}, {}
    for c in cands:
        useless = kind and perf and c.model.kind == "llm" and perf.fitness(c.model.name, kind) == 0
        small = c.model.kind == "llm" and TIERS.index(c.model.tier) < TIERS.index(min_tier)
        mc, ac, why = candidate_calls(gate, perf, c, within, tpc, now, "below min_tier" if small else
                                      "no usable answers for this kind" if useless else
                                      store.canary and store.canary.blocked(c), mode)
        cap[c.key], limit[c.key] = int(mc), why          # finite: the one-call-at-a-time cap always applies
        if ac is not None:
            acct_cap[c.account.name] = min(acct_cap.get(c.account.name, ac), ac)
    # an account's models share its account-wide limits and its call slots: both cap the sum over its models
    acct_sum, fastest, shared = {}, {}, {}
    for c in cands:
        a, q = c.account.name, (c.account.name, c.quota_model)
        more = max(0, cap[c.key] - shared.get(q, 0))              # two names on one model's limits count once
        shared[q] = shared.get(q, 0) + more
        acct_sum[a] = acct_sum.get(a, 0) + more
        if cap[c.key]:
            fastest[a] = min(fastest.get(a, 10 ** 9), _p50(perf, c))
    slots = {c.account.name: c.account.idle_slots if mode == "idle" else c.account.max_concurrency for c in cands}
    bought = {}                                      # an account's credits go furthest on its cheapest usable model
    for c in cands:
        n = _credit_calls(gate, c, within, tpc, now, mode)
        if n is not None:
            bought[c.account.name] = max(bought.get(c.account.name, 0), n if cap[c.key] else 0)
    acct_total = {a: int(min(acct_cap.get(a, 10 ** 9), n, bought.get(a, 10 ** 9), within / fastest[a] * slots[a] if a in fastest else 0))
                  for a, n in acct_sum.items()}
    acct_left = dict(acct_total)
    left = dict(cap)
    committed = {c.key: 0 for c in cands}
    uncovered = beyond = 0
    with store._db() as c:                                       # includes tasks that become due inside the horizon
        queued = c.execute("""SELECT * FROM tasks WHERE status='queued' AND (expires_at IS NULL OR expires_at>?)
            ORDER BY priority DESC LIMIT 5000""", (now,)).fetchall()          # by the index alone: sorting a large backlog takes seconds
        more = c.execute("SELECT COUNT(*) FROM tasks WHERE status='queued'").fetchone()[0] - len(queued) if len(queued) == 5000 else 0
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
    uncovered += more if uncovered else 0            # the first 5000 did not fit, so the rest does not either
    cands = [c for c in cands if store.reg.filter_reason({"data": data}, c) is None]
    shown = {c.account.name: c.model.provider for c in cands if c.account.name not in http}
    by_provider = {}
    for a, prov in shown.items():
        p = by_provider.setdefault(prov, {"trains_on_inputs": store.reg.data_policy(prov)["trains_on_inputs"],
                                          "calls": 0, "committed": 0, "free": 0})
        p["calls"] += acct_total[a]
        p["committed"] += sum(committed[c.key] for c in cands if c.account.name == a)
        p["free"] += acct_left[a]
    by_model, tier_acct = {}, {}
    for c in cands:
        a = c.account.name
        m = by_model.setdefault(c.model.name, {"tier": c.model.tier, "provider": c.model.provider, "calls": 0,
                                               "committed": 0, "free": 0, "limited_by": [], "accounts": []})
        m["calls"] += min(cap[c.key], acct_total[a])
        m["committed"] += committed[c.key]
        m["free"] += min(left[c.key], acct_left[a])
        m["limited_by"] = sorted(set(m["limited_by"]) | ({limit[c.key]} if limit[c.key] else set()))
        m["accounts"].append(a)
        if a in http:
            continue
        t = tier_acct.setdefault((c.model.tier, a), [0, 0, 0])
        t[0], t[1], t[2] = t[0] + cap[c.key], t[1] + committed[c.key], t[2] + left[c.key]
    by_tier = {t: {"calls": 0, "committed": 0, "free": 0} for t in TIERS}
    for (tier, a), (n, com, lf) in tier_acct.items():
        by_tier[tier]["calls"] += min(n, acct_total[a])
        by_tier[tier]["committed"] += com
        by_tier[tier]["free"] += min(lf, acct_left[a])
    upstreams = {n[3:]: {k: by_model[n][k] for k in ("calls", "committed", "free", "limited_by")}
                 for n in list(by_model) if n in http}
    by_model = {n: m for n, m in by_model.items() if n not in http}
    tot = {"calls": sum(acct_total[a] for a in shown),
           "committed": sum(m["committed"] for m in by_model.values()),
           "free": sum(acct_left[a] for a in shown)}
    you = store.own_share(client_id, mode, tot["calls"], within, now) if client_id else None
    return {"computed_at": now, "within_s": within, "tokens_per_call_assumed": tpc, "data": data, "mode": mode, "kind": kind, "min_tier": min_tier,
            **({"you": you} if you else {}),
            "totals": {**tot, "queued_not_covered": uncovered, "queued_due_after_horizon": beyond},
            "by_provider": by_provider, "by_tier": by_tier, "by_model": by_model, "by_upstream": upstreams,
            "notes": ["models of one account share its budget, so by_model and by_tier figures are each a maximum and "
                      "must not be added up; totals counts every account once",
                      "calls = what the limits allow in the horizon (the smallest of request and token limits); "
                      "committed = queued work, assigned cheapest-sufficient-model first; free = calls - committed, "
                      "also limited by what is left of an account's shared budget",
                      "committed counts all clients, so two clients planning on `free` do not double-count the slack",
                      "estimate only: one call per task, no new submissions, no retries; idle mode spends what "
                      "interactive and normal work leaves, so `free` is an upper bound for idle backfills"]}
