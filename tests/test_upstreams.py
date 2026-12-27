"""Upstream APIs (issue #7): shapes, redirects, binary answers, per-client cache, pacing and fairness of batches."""
import copy
import os
import sys
import time

import httpx
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_tasks import Env, T0  # noqa: E402
from test_policies import ENV3, REG3  # noqa: E402
from intello import capacity, registry, tasks, taskworker  # noqa: E402


def reg(**ups):
    r = copy.deepcopy(REG3)
    r["upstreams"] = {n.replace("_", "-"): {"base_url": "https://api.example.org", "path_prefix": "/", "max_concurrency": 1,
                      "limits": [{"unit": "requests", "mode": "interval", "every_s": 2}], **u} for n, u in ups.items()}
    return r


def make(handler, **ups):
    e = Env(env={**ENV3, "TOK": "s3cret"}, reg=reg(**ups))
    e.seen = []

    def h(request):
        e.seen.append(request)
        return handler(request)
    e.worker.http_transport = httpx.MockTransport(h)
    return e


def ask(e, up="lib", client=None, key=None, cache=True, **req):
    body = {"upstream": up, "request": {"path": "/x", **req}, "mode": "idle", "cache": cache}
    if key:
        body["key"] = key
    return e.store.submit(client or e.client, body)[1]


def result(e, t, client=None):
    return e.store.get((client or e.client)["client_id"], t["task_id"])


def test_redirects_stay_on_allowed_hosts_and_drop_the_credential():
    def h(r):
        if r.url.host == "api.example.org":
            return httpx.Response(302, headers={"location": {"/ok": "https://files.cdn.org/a.json", "/bad": "http://10.0.0.1/a",
                                                             "/fake": "https://evilcdn.org/a"}[r.url.path]})
        return httpx.Response(200, json={"host": r.url.host})
    e = make(h, lib={"redirect_hosts": ["cdn.org"], "auth": {"in": "header", "name": "X-Key", "env": ["TOK"]}})
    good = ask(e, path="/ok")
    e.run(e.cycle())
    assert result(e, good)["result"]["http"]["json"] == {"host": "files.cdn.org"}
    assert e.seen[0].headers["x-key"] == "s3cret" and "x-key" not in e.seen[1].headers
    for p in ("/bad", "/fake"):
        n = len(e.seen)
        e.t[0] += 5
        t = ask(e, path=p)
        e.run(e.cycle())
        assert result(e, t)["result"]["http"]["status"] == 302 and len(e.seen) == n + 1     # target never contacted


def test_binary_answers_are_fetched_from_content_url_and_never_inlined():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    png = b"\x89PNG\r\n" + bytes(range(256))
    e = make(lambda r: httpx.Response(200, content=png, headers={"content-type": "image/png"}), lib={})
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c, h = TestClient(app), {"X-Intello-Client": "tester"}
    t = ask(e)
    e.run(e.cycle())
    r = result(e, t)["result"]["http"]
    assert r["content_type"] == "image/png" and r["bytes"] == len(png) and "base64" not in r
    assert "base64" not in str(e.store.events_since(e.client["client_id"]))
    got = c.get(r["content_url"], headers=h)
    assert got.content == png and got.headers["content-disposition"] == "attachment"
    assert c.get(r["content_url"], headers={"X-Intello-Client": "someone-else"}).status_code == 404


def test_xml_and_an_oversized_answer(monkeypatch):
    e = make(lambda r: httpx.Response(200, text="<a>1</a>", headers={"content-type": "text/xml"}), lib={})
    t = ask(e)
    e.run(e.cycle())
    assert result(e, t)["result"]["http"]["text"] == "<a>1</a>"
    monkeypatch.setattr(taskworker, "HTTP_MAX_BYTES", 4)
    e.t[0] += 5
    t = ask(e, path="/y")
    e.run(e.cycle())
    assert result(e, t)["error"]["code"] == "response_too_large"


def test_user_agent_headers_form_and_method_rules():
    e = make(lambda r: httpx.Response(200, json={}), lib={"headers": {"Accept": "application/xml"}},
             sparql={"methods": ["GET", "POST"]})
    ask(e)
    ask(e, "sparql", method="POST", form={"query": "SELECT 1"})
    e.run(e.cycle())
    get, post = sorted(e.seen, key=lambda r: r.method)
    assert get.headers["user-agent"].startswith("Lintello/") and get.headers["accept"] == "application/xml"
    assert post.content == b"query=SELECT+1" and post.headers["content-type"] == "application/x-www-form-urlencoded"
    for bad in ({"method": "POST"}, {"method": "DELETE"}, {"form": {"a": 1}}):            # lib is GET only
        with pytest.raises(tasks.TaskError):
            ask(e, **bad)


def test_a_shared_graphql_token_cannot_write():
    e = make(lambda r: httpx.Response(200, json={}), gql={"methods": ["POST"], "graphql_read_only": True})
    ask(e, "gql", method="POST", body={"query": "query { books { title } }"})
    for q in ("mutation { x }", "query a { b } mutation c { d }", None):
        with pytest.raises(tasks.TaskError):
            ask(e, "gql", method="POST", body={"query": q})


def test_cache_answers_the_same_client_without_a_call_and_never_another_one():
    e = make(lambda r: httpx.Response(200, json={"n": len(e.seen)}), lib={"cache_ttl_s": 1000})
    ask(e, query={"q": "a", "r": 1})
    e.run(e.cycle())
    again = ask(e, query={"r": 1, "q": "a"})                       # done at submit, whatever the parameter order
    assert again["status"] == "done" and again["usage"]["cached"] and again["result"]["http"]["json"] == {"n": 1}
    other = ask(e, client=e.store.ensure_client("other"), query={"q": "a", "r": 1})
    assert other["status"] == "queued"
    assert ask(e, query={"q": "a", "r": 1}, cache=False)["status"] == "queued"
    e.t[0] += 1001
    assert ask(e, query={"q": "a", "r": 1})["status"] == "queued"  # expired


def test_errors_are_not_cached():
    e = make(lambda r: httpx.Response(404, json={}), lib={"cache_ttl_s": 1000})
    ask(e)
    e.run(e.cycle())
    assert ask(e)["status"] == "queued"


def test_a_batch_of_500_is_one_paced_queue_and_does_not_hide_model_tasks():
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    out = e.store.submit_batch(e.client, [{"upstream": "lib", "request": {"path": f"/isbn/{i}"}, "mode": "idle"}
                                          for i in range(500)])
    assert all(o["http_status"] == 202 for o in out)
    e.t[0] += 1
    _, llm = e.submit(mode="idle")                                 # younger than the whole batch, same priority
    for _ in range(20):                                            # 10 seconds, two passes a second
        e.run(e.cycle())
        e.t[0] += 0.5
    assert len(e.seen) == 4       # one queue, not 500 timers: 2 s interval / 0.8, background work leaves 20 % free
    assert e.store.row(llm["task_id"])["status"] == "done"
    f = capacity.forecast(e.store, e.gate, e.perf, 600, 1500, e.t[0])
    assert f["by_upstream"]["lib"]["committed"] > 200 and f["totals"]["committed"] == 0
    assert "up:lib" not in f["by_model"]


def test_a_policy_naming_a_model_that_left_the_registry_does_not_break_the_client():
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    e.store.set_policy(e.client["client_id"], {"models": ["small", "mid"]})
    del e.reg.models["mid"]
    st, _ = e.store.submit(e.store.ensure_client("tester"), {"prompt": "p"})
    assert st == 202


def test_leaked_reasoning_is_stripped_from_answers():
    assert taskworker.parse_output('<thought>hmm {"a"}</thought>\n{"a": 1}', {"format": "json"}) == (True, {"json": {"a": 1}})
    assert taskworker.parse_output("<think>x</think>Hello <b>you</b>", {"format": "text"}) == (True, {"text": "Hello <b>you</b>"})


def test_the_shipped_registry_loads_and_every_upstream_is_well_formed():
    r = registry.load()
    for n, u in r.upstreams.items():
        assert u["base_url"].startswith("http") and u["limits"], n
        assert set(u.get("methods", ["GET"])) <= {"GET", "POST"}, n


def test_an_upstream_without_its_key_says_so_before_and_at_submit():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = make(lambda r: httpx.Response(200, json={}), lib={},
             paid={"key_required": True, "auth": {"in": "header", "name": "X-Key", "env": ["PAID_KEY", "ALT_KEY"]}})
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    p = c.get("/api/v1/ping").json()
    assert p["upstreams"] == ["lib"] and p["upstreams_missing_key"] == {"paid": ["PAID_KEY", "ALT_KEY"]}
    avail = {m["name"]: m["available"] for m in c.get("/api/v1/models").json()["models"] if m["kind"] == "http"}
    assert avail == {"up:lib": True, "up:paid": False}
    r = c.post("/api/v1/tasks/validate", json={"upstream": "paid", "request": {"path": "/x"}})
    assert r.status_code == 422 and r.json()["error"]["reason"] == "missing_key" and "PAID_KEY" in r.json()["error"]["detail"]


def test_graphql_rate_limit_inside_a_200_is_a_hold_not_an_answer():
    answers = [{"errors": [{"message": "Too many requests, slow down"}]}, {"data": {"books": []}}]
    e = make(lambda r: httpx.Response(200, json=answers.pop(0)), gq={"graphql_read_only": True, "methods": ["POST"]})
    t = ask(e, up="gq", method="POST", body={"query": "{ books { id } }"})
    e.run(e.cycle())
    r = result(e, t)
    assert r["status"] == "queued" and r["attempts"] == 0
    e.run(e.cycle())
    assert len(e.seen) == 1                                    # held
    e.t[0] += 200
    e.run(e.cycle())
    assert result(e, t)["result"]["http"]["json"] == {"data": {"books": []}}


def test_other_graphql_errors_are_answers():
    e = make(lambda r: httpx.Response(200, json={"errors": [{"message": "field 'x' not found"}]}),
             gq={"graphql_read_only": True, "methods": ["POST"]})
    t = ask(e, up="gq", method="POST", body={"query": "{ x }"})
    e.run(e.cycle())
    assert result(e, t)["status"] == "done"


def test_timeout_and_several_path_prefixes_come_from_the_registry():
    e = make(lambda r: httpx.Response(200, json=dict(r.extensions["timeout"])), slow={"timeout_s": 90}, lib={"path_prefix": ["/a", "/b"]})
    t = ask(e, up="slow")
    e.run(e.cycle())
    assert result(e, t)["result"]["http"]["json"]["read"] == 90
    ask(e, path="/b/1")
    with pytest.raises(tasks.TaskError):
        ask(e, path="/c")


def test_a_plain_api_that_refuses_far_below_its_known_rate_is_only_waited_for():
    n = [0]

    def h(r):
        n[0] += 1
        return httpx.Response(429, headers={"retry-after": "30"}) if n[0] % 21 == 0 else httpx.Response(200, json={})
    e = make(h, lib={"limits": [{"unit": "requests", "amount": 200, "mode": "rolling", "per": "minute"}]})
    for i in range(60):
        ask(e, path=f"/{i}")
    for _ in range(200):
        e.t[0] += 1
        e.run(e.cycle())
    assert n[0] == 62                                                    # 60 answers and 2 refusals in 200 s: no slower pace
    assert e.gate.pacer.state("up:lib/up:lib").get("current_interval_s") is None


def test_a_stated_reset_is_waited_for_without_trying_every_minute():
    n, reset = [0], []

    def h(r):
        n[0] += 1
        if e.t[0] < reset[0]:                                            # Munito's words, 2026-12-26; its header says 60 s
            at = time.strftime("%Y-%m-%d %H:%M", time.gmtime(reset[0]))
            return httpx.Response(429, headers={"retry-after": "60"}, json={"detail": f"The daily free limit of x is reached. It resets at {at} UTC. Add credits to continue now."})
        return httpx.Response(200, json={})
    e = make(h, lib={"limits": [{"unit": "requests", "amount": 200, "mode": "rolling", "per": "minute"}]})
    reset.append((e.t[0] // 60 + 300) * 60)
    t = ask(e)
    for _ in range(299):
        e.run(e.cycle())
        e.t[0] += 60
    assert n[0] == 1 and result(e, t)["status"] == "queued"
    at = time.strftime("%Y-%m-%dT%H:%M:00Z", time.gmtime(reset[0]))      # so that a client can pause its run by itself
    assert ask(e, path="/2")["held_until"] == at == e.store.list(e.client["client_id"], status="queued")[-1]["held_until"]
    e.t[0] += 120
    e.run(e.cycle())
    assert result(e, t)["status"] == "done" and result(e, t)["held_until"] is None and ask(e, path="/3")["held_until"] is None
    assert e.gate.pacer.state("up:lib/up:lib") == {"state": "normal"}    # the day was used up, the pace was fine


@pytest.mark.parametrize("body, wait", [
    ({"errors": [{"message": "you have used up your daily free allocation of 10,000 neurons", "code": 3036}]}, None),
    ({"error": {"code": 429, "message": "You exceeded your current quota. " + "x" * 500, "details": [
        {"violations": [{"quotaId": "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier", "quotaValue": "1000"}]},
        {"retryDelay": "43369s"}]}}, 43369)])
def test_the_end_of_a_daily_allowance_is_known_from_cloudflare_and_google(body, wait):
    e = make(lambda r: httpx.Response(429, json=body), lib={})
    t, start = ask(e), e.t[0]
    e.run(e.cycle())
    until = start + wait if wait else start + 86400 - start % 86400
    assert tasks.parse_ts(result(e, t)["held_until"]) == pytest.approx(until, abs=2)
    assert e.gate.pacer.state("up:lib/up:lib") == {"state": "normal"}


def test_an_upstream_address_may_name_a_variable():
    seen = []
    e = make(lambda r: seen.append(str(r.url)) or httpx.Response(200, json={}), lib={"base_url": "https://lib.example/accounts/{ACC}/@cf"})
    e.worker.env = {**e.worker.env, "ACC": "a1"}
    ask(e)
    e.run(e.cycle())
    assert seen and seen[0].startswith("https://lib.example/accounts/a1/@cf/")


def test_a_server_error_of_a_plain_api_still_teaches_a_slower_pace():
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    lib = next(c for c in e.reg.candidates(e.worker.env) if c.key.startswith("up:lib"))
    for _ in range(4):
        e.gate.record(lib, 0, "idle")
        e.t[0] += 5
    e.gate.failed(lib, None, "HTTP 503")
    assert e.gate.pacer.state(lib.key)["safe_interval_s"]


def test_a_timeout_of_a_service_that_states_its_rate_teaches_no_slower_pace():
    """Munito: 66 calls a minute ran without a failure, and its outages came at 2 to 8 a minute; the learned pace then
    let 2 a minute through for 40 minutes."""
    e = make(lambda r: httpx.Response(200, json={}),
             lib={"limits": [{"unit": "requests", "amount": 200, "per": "minute", "mode": "rolling"}]})
    lib = next(c for c in e.reg.candidates(e.worker.env) if c.key.startswith("up:lib"))
    for reason in ("timeout", "timeout", "HTTP 503"):
        for _ in range(4):
            e.gate.record(lib, 0, "idle")
            e.t[0] += 5
        e.t[0] = max(e.t[0], e.gate.failed(lib, None, reason) + 1)
    state = e.gate.pacer.state(lib.key)
    assert state["failures"] and not state["safe_interval_s"]
    e.t[0] += 7 * 3600                                                  # no recent proof that this pace is fine
    for _ in range(4):
        e.gate.record(lib, 0, "idle")
        e.t[0] += 5
    e.gate.failed(lib, None, "429")                                     # "too many requests" still does
    assert e.gate.pacer.state(lib.key)["safe_interval_s"]


def test_an_overloaded_service_costs_the_task_no_attempt():
    """Munito answered 529 for 20 minutes: a title check had used up its three attempts after six."""
    busy = [True]
    e = make(lambda r: httpx.Response(529 if busy[0] else 200, json={}), lib={})
    tid = ask(e)["task_id"]
    for _ in range(6):
        e.run(e.cycle())
        assert e.store.row(tid)["status"] == "queued"
        e.t[0] += 3700
    busy[0] = False
    e.run(e.cycle())
    assert e.store.row(tid)["status"] == "done" and len(e.seen) == 7


def test_calls_that_fail_together_make_one_pause():
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    lib = next(c for c in e.reg.candidates(e.worker.env) if c.key.startswith("up:lib"))
    first = e.gate.failed(lib, None, "HTTP 529")
    e.t[0] += 3                                                         # the second call was under way when the pause began
    assert e.gate.failed(lib, None, "HTTP 529") == first and e.gate.pacer.state(lib.key)["failures"] == 1
    e.t[0] = first + 1
    assert e.gate.failed(lib, None, "HTTP 529") - e.t[0] > 1.5 * (first - T0)   # a new failure after it does double it


def test_a_refusal_at_a_pace_that_was_fine_an_hour_ago_teaches_no_slower_one():
    """NVIDIA answered 429 at 2 calls a minute after 20 a minute all day: a wait of 44 s between calls was learned."""
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    lib = next(c for c in e.reg.candidates(e.worker.env) if c.key.startswith("up:lib"))

    def calls(n, gap):
        for _ in range(n):
            e.gate.record(lib, 0, "idle")
            e.t[0] += gap
    calls(20, 3)
    e.t[0] += 3600
    calls(2, 25)
    until = e.gate.failed(lib, None, "429")
    assert until > e.t[0] and not e.gate.pacer.state(lib.key)["safe_interval_s"]
    e.t[0] += 3600
    calls(20, 2)                                                        # as fast as ever before: now it may well be us
    e.gate.failed(lib, None, "429")
    assert e.gate.pacer.state(lib.key)["safe_interval_s"]


def test_a_busy_service_that_refuses_now_and_then_is_asked_again_soon():
    """nemotron-3.5-super-vl: nine refusals in 75 minutes with good answers between them ended in a pause of 64 minutes."""
    e = make(lambda r: httpx.Response(200, json={}), lib={})
    lib = next(c for c in e.reg.candidates(e.worker.env) if c.key.startswith("up:lib"))
    for _ in range(20):
        e.gate.record(lib, 0, "idle")
        e.t[0] += 3
    e.t[0] += 600
    for _ in range(9):
        e.gate.record(lib, 0, "idle")
        e.gate.succeeded(lib)
        e.t[0] += 5
        pause = e.gate.failed(lib, None, "429") - e.t[0]
        assert pause < 40
        e.t[0] += pause + 1
    until = e.gate.failed(lib, None, "429")
    for _ in range(6):                                                  # the other calls under way are refused with it
        e.t[0] += 1
        assert e.gate.failed(lib, None, "429") == until
    for longer in (50, 100):                                            # but refused again after each pause: longer each time
        e.t[0] = until + 1
        until = e.gate.failed(lib, None, "429")
        assert until - e.t[0] > longer
