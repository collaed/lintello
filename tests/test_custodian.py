"""Custodian: the daily review of provider listings (new, paid, missing, failing models)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from test_tasks import Env, T0  # noqa: E402
from test_policies import ENV3, REG3, cand  # noqa: E402
from intello import custodian as cu, discover, freelist, llmcall, registry  # noqa: E402

GOOD = '{"count": 42, "colour": "blue"}'
CURATED = [("p1", "p1-1"), ("p2", "p2-1"), ("p3", "p3-1")]


def rec(prov, mid, free=True, ctx=100000, features=("text",)):
    return {"provider": prov, "id": mid, "context_window": ctx, "max_output_tokens": None, "features": list(features), "free": free}


def make(extra=(), curated=CURATED, status=None, answer=GOOD):
    async def caller(c, messages, max_tokens):
        return llmcall.CallResult(answer, 50, 10, {})
    e = Env(env=ENV3, reg=REG3, caller=caller)
    e.found = {"status": status or {p: "9 chat models" for p in ("p1", "p2", "p3")},
               "models": [rec(p, m) for p, m in curated] + list(extra)}
    e.readme, e.status, e.topic = "", "{}", "{}"
    e.path = os.path.join(os.path.dirname(e.gate.db_path), "auto.json")
    e.cust = cu.Custodian(e.reg, e.gate, e.store.canary, e.path, lister=lambda env: e.found, every_s=86400,
                           directory=lambda url: {freelist.URL: e.readme, freelist.TESTED_URL: e.status, freelist.TOPIC_URL: e.topic}[url])
    e.cust._raw = lambda: REG3
    e.worker.custodian = e.cust
    return e


def test_a_new_free_model_is_used_only_after_its_canary_and_survives_a_restart():
    e = make([rec("p1", "org/nova-70b", features=("text", "vision"))])
    rep = e.run(e.cust.run())
    assert rep["added"] == ["nova-70b"]
    m = e.reg.models["nova-70b"]
    assert m.probation and m.tier == "medium" and m.rules and {"vision", "json"} <= m.features    # never "large" on a name
    nova = cand(e, "nova-70b")
    assert e.store.canary.blocked(nova) == "probation"
    for _ in range(5):
        e.run(e.worker.run_canary())
    assert e.store.canary.blocked(nova) is None
    reg2 = registry.Registry({n: m for n, m in e.reg.models.items() if n != "nova-70b"}, e.reg.accounts, e.reg.providers)
    cu.Custodian(reg2, e.gate, e.store.canary, e.path)
    assert reg2.models["nova-70b"].model_id == "org/nova-70b"


def test_paid_tiny_preview_and_alias_models_are_not_added():
    e = make([rec("p1", "a", free=False), rec("p1", "b", ctx=2000), rec("p1", "c-preview"), rec("p1", "d-latest"),
              rec("p1", "llama-guard-3-8b"), rec("p1", "~x/glm-latest:free"), rec("p1", "p1/free"),
              rec("p1", "e", ctx=None)])
    assert e.run(e.cust.run())["added"] == []


def test_a_model_that_becomes_paid_is_disabled_until_it_is_free_again_even_with_canaries_off():
    e = make()
    e.store.canary.every_s = 0
    e.found["models"][0]["free"] = False
    assert e.run(e.cust.run())["now_paid"] == ["small"]
    _, t = e.submit(mode="interactive")
    e.run(e.cycle())
    assert e.store.row(t["task_id"])["model_used"] == "mid"
    e.found["models"][0]["free"] = True
    assert e.run(e.cust.run())["free_again"] == ["small"] and e.store.canary.blocked(cand(e, "small")) is None


def test_missing_models_are_reported_not_removed_and_a_failed_listing_proves_nothing():
    e = make(curated=CURATED[1:])
    e.found["status"]["p1"] = "HTTP 500"
    rep = e.run(e.cust.run())
    assert rep["not_listed"] == [] and rep["providers"]["p1"] == "HTTP 500"
    e.found["models"].append(rec("p1", "other-1", free=False))
    e.found["status"]["p1"] = "1 chat models"
    assert e.run(e.cust.run())["not_listed"] == ["small"] and "small" in e.reg.models
    assert e.store.canary.blocked(cand(e, "small")) is None


def test_a_free_model_that_newly_appears_is_reported_even_when_it_cannot_be_added():
    """NVIDIA and Munito list no context size, and all of Kilo's models share one allowance: a new model there went unnoticed."""
    e = make([rec("p1", "old", ctx=None)])
    assert e.run(e.cust.run())["new_listed"] == {}                      # a first reading has nothing to compare with
    e.found["models"] += [rec("p1", "org/new", ctx=None), rec("p1", "org/paid", ctx=None, free=False), rec("p2", "org/nova-70b")]
    rep = e.run(e.cust.run())
    assert rep["new_listed"] == {"p1": ["org/new"], "p2": ["org/nova-70b"]} and rep["added"] == ["nova-70b"]
    e.found["models"], kept = [], e.found["models"]                     # a failed listing does not make everything new again
    e.run(e.cust.run())
    e.found["models"] = kept
    assert e.run(e.cust.run())["new_listed"] == {}


def test_a_provider_whose_models_share_one_allowance_gets_no_additions(monkeypatch):
    monkeypatch.setattr(cu, "REPORT_ONLY", ("p1",))
    e = make([rec("p1", "org/nova-70b"), rec("p2", "org/other-70b")])
    assert e.run(e.cust.run())["added"] == ["other-70b"]


def test_kilo_is_listed_without_a_key(monkeypatch):
    seen = []

    class R:
        status_code = 200
        json = staticmethod(lambda: {"data": [
            {"id": "stealth/x", "isFree": True, "context_length": 1000, "architecture": {"output_modalities": ["text"]}},
            {"id": "big/paid", "isFree": False, "context_length": 1000, "architecture": {"output_modalities": ["text"]}},
            {"id": "lab/song", "isFree": True, "context_length": 1000, "architecture": {"output_modalities": ["audio"]}}]})
    monkeypatch.setattr(discover.httpx, "get", lambda url, headers, timeout: seen.append((url, headers)) or R)
    out = discover.discover({})
    assert [(m["id"], m["free"]) for m in out["models"]] == [("stealth/x", True), ("big/paid", False)]
    assert len(seen) == 1 and not seen[0][1] and out["status"]["munito"] == "no key"


def test_additions_are_capped_per_run_and_in_total():
    e = make([rec("p1", f"m{i}", ctx=100000 + i) for i in range(40)])
    counts = []
    for _ in range(5):
        counts.append(len(e.run(e.cust.run())["added"]))
    assert counts == [4, 4, 4, 0, 0]


def test_an_added_model_that_keeps_failing_is_dropped_and_not_added_again_for_a_month():
    e = make([rec("p1", "dud")], answer="nonsense")
    e.run(e.cust.run())
    e.t[0] += 8 * 86400
    e.found["models"] = [r for r in e.found["models"]]
    rep = e.run(e.cust.run())
    assert rep["dropped"] == ["dud"] and "dud" not in e.reg.models
    e.t[0] += 86400
    assert e.run(e.cust.run())["added"] == []
    e.t[0] += 30 * 86400
    assert e.run(e.cust.run())["added"] == ["dud"]


def test_it_runs_once_a_day_and_retries_sooner_when_nothing_answered():
    e = make()
    n = []
    real = e.cust.lister
    e.cust.lister = lambda env: (n.append(1), real(env))[1]
    for _ in range(3):
        e.run(e.cust.run_if_due())
    assert len(n) == 1
    e.t[0] += 86401
    e.found = {"status": {p: "error: ConnectError" for p in ("p1", "p2", "p3")}, "models": []}
    e.run(e.cust.run_if_due())
    e.t[0] += 3601
    e.run(e.cust.run_if_due())
    assert len(n) == 3


def test_a_listed_model_the_canary_already_rejected_is_not_new():
    e = make([rec("p1", "old-pro")])
    with e.gate._db() as c:
        c.execute("INSERT INTO canaries VALUES ('a1/old-pro', ?, 0, 1, 1, 'gone')", (T0,))
    e.store.canary.__init__(e.gate, 86400)
    assert e.run(e.cust.run())["added"] == []


def test_canaries_are_weekly_on_an_account_with_a_monthly_budget():
    import copy
    reg = copy.deepcopy(REG3)
    reg["accounts"]["a1"]["limits"] = [{"unit": "requests", "amount": 1000, "per": "month", "mode": "fixed"}]
    e = Env(env=ENV3, reg=reg)
    small, mid = cand(e, "small"), cand(e, "mid")
    e.store.canary.record(small, True)
    e.store.canary.record(mid, True)
    e.t[0] += 2 * 86400
    assert [c.model.name for c in e.store.canary.due([small, mid], e.t[0])] == ["mid"]
    e.t[0] += 5 * 86400 + 1
    assert len(e.store.canary.due([small, mid], e.t[0])) == 2


@pytest.mark.parametrize("mid,tier", [("meta/llama-3.1-8b-instruct", "lite"), ("qwen-120b", "medium"), ("gemini-9-flash-lite", "lite"),
                                      ("minimax-m3", "medium"), ("gemini-9-pro", "medium"), ("glm-4.7b", "lite")])
def test_tier_guess(mid, tier):
    assert cu.guess_tier(mid) == tier


def test_report_over_http():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from intello.routes import task_routes
    e = make([rec("p1", "nova")])
    app = FastAPI()
    task_routes.install(app, e.store, e.gate, e.worker, e.reg, e.perf, start_worker=False)
    c = TestClient(app)
    assert c.post("/api/v1/admin/custodian/run").json()["added"] == ["nova"]
    r = c.get("/api/v1/models/changes").json()
    assert r["added_by_custodian"]["nova"]["accounts"] == {"a1": "probation"} and r["last_run"] == T0
    json.dumps(r)


def test_an_added_model_gets_its_providers_request_defaults():
    e = make([rec("p1", "org/nova-70b")])
    e.reg.providers["p1"]["request_defaults"] = {"reasoning": {"max_tokens": 1000}}
    e.run(e.cust.run())
    assert e.reg.models["nova-70b"].request_defaults == {"reasoning": {"max_tokens": 1000}}


def entry(name, base, models="m-1, m-2", limits="30 RPM", note="Free gateway, no credit card.", pad=""):
    return "\n".join(pad + x for x in (
        f"### [{name}](https://{name.lower()}.example/docs) \U0001F1FA\U0001F1F8", "", f"> {note}", "", "| Detail | Info |", "|---|---|",
        f"| **Free Models** | {models} |", f"| **Rate Limits** | {limits} ([source](https://{name.lower()}.example/limits)) |",
        f"| **OpenAI Compat** | \u2705 Yes - `{base}` |", "", "---", ""))


def readme(*entries):
    return "# List\n\n## Providers\n\n" + "\n".join(entries) + "\n## Notes\n\n### Not a provider\n\ntext\n"


def test_the_public_list_is_read_whatever_its_indentation():
    got = freelist.parse(readme(entry("Alpha", "https://api.alpha.example/v1", note="Works with no API key and no account."),
                                entry("Beta", "https://beta.example/v1", pad="  ")))
    assert list(got) == ["Alpha", "Beta"]
    assert got["Alpha"] == {"url": "https://alpha.example/docs", "api": "https://api.alpha.example/v1", "models": "m-1, m-2",
                            "limits": "30 RPM (https://alpha.example/limits)", "no_key": True}
    assert got["Beta"]["no_key"] is False and got["Beta"]["api"] == "https://beta.example/v1"


def test_the_custodian_reports_what_changed_in_the_public_list_and_uses_none_of_it():
    e = make()
    e.reg.providers["p1"]["base_url"] = "https://api.alpha.example/v1"
    alpha, beta, gamma = (entry(n, f"https://api.{n.lower()}.example/v1") for n in ("Alpha", "Beta", "Gamma"))
    e.readme = readme(alpha, beta)
    models = set(e.reg.models)
    first = e.run(e.cust.run())["public_list"]
    assert first == {"status": "2 providers", "new": [], "changed": [], "gone": []}          # the first reading is the baseline
    e.readme = readme(alpha, entry("Beta", "https://api.beta.example/v1", limits="5 RPM"), gamma)
    assert e.run(e.cust.run())["public_list"] == {
        "status": "3 providers", "new": ["Gamma"], "gone": [],
        "changed": [{"name": "Beta", "limits": ["30 RPM (https://beta.example/limits)", "5 RPM (https://beta.example/limits)"]}]}
    r = e.cust.report()["public_list"]
    assert r["used_here"] == ["Alpha"] and set(r["not_used_here"]) == {"Beta", "Gamma"}
    assert set(e.reg.models) == models and "gamma" not in json.dumps(e.reg.providers).lower()


@pytest.mark.parametrize("broken", ["", "404: Not Found", None])
def test_an_unreadable_list_changes_nothing(broken):
    e = make()
    e.readme = readme(*(entry(n, f"https://api.{n.lower()}.example/v1") for n in ("Alpha", "Beta", "Gamma")))
    e.run(e.cust.run())
    good = e.readme
    if broken is None:
        def down(url):
            raise OSError("no route")
        e.cust.directory = down
    e.readme = broken
    rep = e.run(e.cust.run())
    assert rep["public_list"]["status"].startswith("failed") and rep["public_list"]["gone"] == [] and rep["providers"]
    e.cust.directory, e.readme = (lambda url: good), good
    assert e.run(e.cust.run())["public_list"] == {"status": "3 providers", "new": [], "changed": [], "gone": []}


def test_the_tested_list_and_the_topic_page_are_read_too():
    e = make()
    e.reg.providers["p1"]["base_url"] = "https://api.alpha.example/v1"
    line = lambda n, ok=1, tag="fast": {"provider": n, "base_url": f"https://api.{n.lower()}.example/v1", "api_key_url": f"https://{n.lower()}.example/keys",
                                        "tagline": tag, "free_models_count": 3, "probe_ok": ok, "probe_untested": 0}
    repo = lambda n: {"full_name": n, "html_url": f"https://github.com/{n}", "description": "a list"}
    e.status = json.dumps({"providers": [line("Alpha"), line("Beta")]})
    e.topic = json.dumps({"items": [repo("a/one"), repo("b/two")]})
    rep = e.run(e.cust.run())
    assert rep["tested_list"] == {"status": "2 providers", "new": [], "changed": [], "gone": []} and rep["topic"]["new"] == []
    assert rep["public_list"]["status"].startswith("failed")            # one list that fails does not stop the others
    e.status = json.dumps({"providers": [line("Alpha", ok=0), line("Beta", ok=2, tag="1,000 a day"), line("Gamma")]})
    e.topic = json.dumps({"items": [repo("a/one"), repo("b/two"), repo("c/three")]})
    rep = e.run(e.cust.run())
    assert rep["tested_list"]["new"] == ["Gamma"] and rep["topic"]["new"] == ["c/three"]
    assert rep["tested_list"]["changed"] == [{"name": "Beta", "limits": ["fast", "1,000 a day"]}]       # a test result is no news
    r = e.cust.report()
    assert r["tested_list"]["used_here"] == ["Alpha"] and r["tested_list"]["not_used_here"]["Beta"] == {
        "url": "https://beta.example/keys", "api": "https://api.beta.example/v1", "models": "", "limits": "1,000 a day",
        "no_key": False, "answered": "2 of 3"}
    assert set(r["topic"]["not_used_here"]) == {"a/one", "b/two", "c/three"}


def test_a_router_added_under_an_older_rule_is_forgotten_at_the_next_start():
    e = make([rec("p1", "org/nova-70b")])
    e.run(e.cust.run())
    st = json.load(open(e.path))
    st["added"]["free"] = {"spec": {**st["added"]["nova-70b"]["spec"], "model": "p1/free"}, "at": T0}
    json.dump(st, open(e.path, "w"))
    reg = registry.Registry({n: m for n, m in e.reg.models.items() if n != "nova-70b"}, e.reg.accounts, e.reg.providers)
    c = cu.Custodian(reg, e.gate, e.store.canary, e.path)
    assert "free" not in reg.models and set(c.st["added"]) == {"nova-70b"}


def test_cloudflares_form_and_decision_models_are_not_chat_models():
    """Live: they want `fields` or `questions` instead of messages and failed their canary every six hours."""
    from intello.custodian import wanted
    rec = lambda i: {"id": i, "free": True, "context_window": 128000, "provider": "cloudflare"}
    assert not any(wanted(rec(f"@cf/cloudflare/{n}")) for n in ("clairic", "clairic-flash", "clef", "clef-2"))
    assert wanted(rec("@cf/zai-org/glm-4.7-flash"))
