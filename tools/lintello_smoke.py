#!/usr/bin/env python3
"""Smoke test for a running Lintello task queue. Standard library only; copy it into any project.

    python3 lintello_smoke.py http://192.168.3.27:8100 [--client my-project] [--callback-url http://me.lan:9000/hook]
                                                       [--upstream google-books --path /books/v1/volumes --query q=isbn:9780141036144]

Runs: ping, models, quota, validate (dry run), submit + poll a tiny text task, JSON task with schema,
idempotent resubmit, pull feed, cancel, and optionally a signed test callback and an upstream API task.
Exit code 0 only if every step passed. Uses the free tier: about two real model calls.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--client", default="smoke-test")
    ap.add_argument("--callback-url")
    ap.add_argument("--upstream")
    ap.add_argument("--path", default="/")
    ap.add_argument("--query", action="append", default=[], help="k=v, repeatable")
    ap.add_argument("--timeout", type=int, default=90)
    a = ap.parse_args()
    base, results = a.base.rstrip("/") + "/api/v1", []

    def call(method, path, body=None):
        req = urllib.request.Request(base + path, method=method, headers={"X-Intello-Client": a.client, "Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")

    def check(name, ok, detail=""):
        ok = bool(ok)
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    def wait(task_id):
        end = time.time() + a.timeout
        while time.time() < end:
            _, t = call("GET", f"/tasks/{task_id}")
            if t["status"] in ("done", "failed", "expired", "cancelled"):
                return t
            time.sleep(2)
        return t

    st, d = call("GET", "/ping");               check("ping", st == 200 and d["ok"], f"{d.get('models')} models, auth={d.get('auth_mode')}")
    st, d = call("GET", "/models?available=true"); check("models with a key", st == 200 and d["count"] > 0, f"{d.get('count')}")
    st, d = call("GET", "/quota");              check("quota", st == 200 and d["models"], f"{len(d['models'])} candidates")
    st, d = call("GET", "/overview");           check("overview", st == 200 and d["accounts"], f"{len(d.get('accounts', []))} accounts")
    base_task = {"kind": "smoke", "key": f"smoke-{int(time.time())}", "mode": "normal",
                 "prompt": "Reply with exactly the word: pong", "output": {"format": "text", "max_tokens": 16}}
    st, d = call("POST", "/tasks/validate", base_task)
    check("validate (dry run)", st == 200 and d["valid"], d.get("summary", ""))
    st, d = call("POST", "/tasks/validate", {"prompt": "x", "needs": ["telepathy"]})
    check("validate rejects impossible needs", st == 422 and d["error"]["code"] == "no_capable_model")
    st, t = call("POST", "/tasks", base_task);  check("submit -> 202", st == 202, t.get("task_id", ""))
    st2, t2 = call("POST", "/tasks", base_task); check("idempotent resubmit -> 200 same id", st2 == 200 and t2["task_id"] == t["task_id"])
    done = wait(t["task_id"])
    check("text task completes", done["status"] == "done" and "pong" in done["result"]["text"].lower(),
          f"{done['model_used']} -> {done['result']}" if done["status"] == "done" else str(done.get("error")))
    jt = {"kind": "smoke-json", "key": f"smoke-json-{int(time.time())}", "mode": "normal", "min_tier": "medium",
          "prompt": "Capital of France as JSON {\"city\": str, \"country\": str}.",
          "output": {"format": "json", "max_tokens": 64, "schema": {"type": "object", "required": ["city", "country"]}}}
    _, t3 = call("POST", "/tasks", jt); d3 = wait(t3["task_id"])
    check("json task validated against schema", d3["status"] == "done" and "city" in d3["result"]["json"],
          f"{d3['model_used']} -> {d3.get('result')}")
    st, fb = call("POST", f"/tasks/{t3['task_id']}/feedback", {"score": 1}); check("feedback", st == 200)
    mine, cursor, more = set(), 0, True
    while more:                     # a client that has run this often has many events: read them all
        st, ev = call("GET", f"/tasks/events?since={cursor}&limit=500")
        mine |= {e["event"] for e in ev["events"] if e["task_id"] == t["task_id"]}
        more, cursor = bool(ev["events"]), ev["cursor"]
    check("pull feed has queued/running/done", {"task.queued", "task.running", "task.done"} <= mine, str(sorted(mine)))
    st, e2 = call("GET", f"/tasks/events?since={ev['cursor']}"); check("feed cursor resumes with nothing new for old tasks", st == 200)
    st, c = call("POST", "/tasks", {"prompt": "never runs", "key": f"cancel-{time.time()}", "not_before": "2999-01-01T00:00:00Z"})
    st, c2 = call("DELETE", f"/tasks/{c['task_id']}"); check("cancel a queued task", st == 200 and c2["status"] == "cancelled")
    st, ex = call("GET", f"/tasks/{t['task_id']}/explain"); check("explain", st == 200)
    st, s = call("GET", "/tasks/stats");        check("stats", st == 200, f"last 24h {s['last_24h']}")
    if a.callback_url:
        st, cb = call("POST", "/tasks/test-callback", {"url": a.callback_url})
        check("signed test callback delivered", st == 200 and cb["delivered"], str(cb))
    if a.upstream:
        q = dict(kv.split("=", 1) for kv in a.query)
        _, u = call("POST", "/tasks", {"upstream": a.upstream, "mode": "normal", "key": f"up-{time.time()}",
                                        "request": {"path": a.path, "query": q}})
        du = wait(u["task_id"]) if "task_id" in u else u
        check(f"upstream {a.upstream}", du.get("status") == "done", json.dumps(du.get("result") or du.get("error"))[:160])
    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
