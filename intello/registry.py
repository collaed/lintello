"""Model capability registry — loads config/models.json.

A *candidate* is one model served through one account (API key). A model that
lists two accounts (e.g. two Google keys) is two candidates with independent quotas.
"""
import json
import os
import time
from dataclasses import dataclass, field

TIERS = {"lite": 0, "medium": 1, "large": 2}
TOKEN_ESTIMATE_SLACK = 1.25   # context_tokens is an estimate, usually high: let a provider decide a close call
PERIOD_S = {"minute": 60, "hour": 3600, "day": 86400, "month": 30 * 86400}

DEFAULT_PATH = os.environ.get(
    "INTELLO_MODELS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "models.json"),
)


@dataclass(frozen=True)
class Rule:
    """One limit. mode: rolling | fixed | interval."""
    unit: str            # requests | tokens | credits (the provider's own billing unit, see Account.credit_prices)
    amount: float
    mode: str
    window_s: float      # window length, or the interval for mode=interval
    reset_at: str = "00:00"
    reset_tz: str = "UTC"

    @classmethod
    def parse(cls, d: dict) -> "Rule":
        mode = d.get("mode", "rolling")
        if mode not in ("rolling", "fixed", "interval"):
            raise ValueError(f"unknown limit mode {mode!r}")
        if mode == "interval":
            window = float(d["every_s"])
        else:
            window = PERIOD_S[d["per"]]
        reset = d.get("reset") or {}
        return cls(d.get("unit", "requests"), float(d.get("amount", 1)), mode, window,
                   reset.get("at", "00:00"), reset.get("tz", "UTC"))


@dataclass(frozen=True)
class Account:
    name: str
    provider: str
    key_env: tuple
    rules: tuple
    max_concurrency: int = 1
    key_optional: bool = False
    # model id -> (credits per million input tokens, per million output tokens)
    credit_prices: dict = field(default_factory=dict, compare=False)
    # {"url", "what"}: a person must claim the allowance there after each daily reset
    claim: dict | None = field(default=None, compare=False)
    ignore_headers: bool = False    # its x-ratelimit headers count something else than the limits here

    @property
    def idle_slots(self) -> int:
        """Calls idle work may have running at once: a model account with several slots keeps one for the other modes."""
        return self.max_concurrency if self.max_concurrency == 1 or self.name.startswith("up:") else self.max_concurrency - 1

    def api_key(self, env=os.environ) -> str:
        for var in self.key_env:
            if env.get(var):
                return env[var]
        return ""


@dataclass(frozen=True)
class Model:
    name: str
    provider: str
    model_id: str
    tier: str
    context_window: int
    max_output_tokens: int
    features: frozenset
    accounts: tuple
    rules: tuple
    request_defaults: dict
    cost_in: float
    cost_out: float
    kind: str = "llm"       # llm | http (an upstream API behind the same quota gate)
    json_mode: bool = False  # accepts response_format json_object (tested by hand; it can only return an object)
    probation: bool = False  # not matched to real tasks until a canary run has passed
    quota_of: str | None = None  # the provider counts calls to this model on that model's limits
    until: str = "9999"  # UTC date from which the provider answers with another model, or none: no longer offered

    @property
    def paid(self) -> bool:
        return self.cost_in > 0 or self.cost_out > 0

    def est_cost(self, in_tokens: int, out_tokens: int) -> float:
        return in_tokens / 1000 * self.cost_in + out_tokens / 1000 * self.cost_out


@dataclass(frozen=True)
class Candidate:
    model: Model
    account: Account

    @property
    def key(self) -> str:
        return f"{self.account.name}/{self.model.name}"

    @property
    def quota_model(self) -> str:
        """The model whose limits a call is counted on."""
        return self.model.quota_of or self.model.name

    def credits(self, tokens: float, out: float | None = None) -> float:
        """What a call costs in the provider's own unit; without a known split a tenth is taken as output. A model
        without a listed price counts at the highest one, so it cannot overrun the free allowance."""
        prices = self.account.credit_prices
        if not prices:
            return 0.0
        pin, pout = prices.get(self.model.model_id) or (max(p[0] for p in prices.values()), max(p[1] for p in prices.values()))
        out = tokens * 0.1 if out is None else out
        return (max(0.0, tokens - out) * pin + out * pout) / 1e6

    @property
    def max_call_tokens(self) -> float:
        """The most one call may use: the smallest token limit of any window, model or account."""
        return min((r.amount for r in self.model.rules + self.account.rules if r.unit == "tokens" and r.mode != "interval"),
                   default=float("inf"))


@dataclass
class Registry:
    models: dict
    accounts: dict
    providers: dict
    defaults: dict = field(default_factory=dict)
    upstreams: dict = field(default_factory=dict)

    def candidates(self, env=os.environ, require_key: bool = True) -> list:
        out, today = [], _today()
        for m in self.models.values():
            if today >= m.until:
                continue
            for an in m.accounts:
                a = self.accounts[an]
                if require_key and not a.api_key(env) and not a.key_optional:
                    continue
                out.append(Candidate(m, a))
        return out

    def base_url(self, provider: str, env=os.environ) -> str:
        return self.providers[provider]["base_url"].format_map(_Env(env))

    def upstream_url(self, up: dict, env=os.environ) -> str:
        return up["base_url"].format_map(_Env(env))

    def capable(self, needs, min_tier="lite", context_tokens=0, max_cost_usd=0.0,
                out_tokens=0, min_context=0, cands=None) -> list:
        """Candidates that could ever serve a task (ignores current quota)."""
        need = set(needs or [])
        floor = TIERS[min_tier]
        res = []
        for c in (cands if cands is not None else self.candidates()):
            m = c.model
            if not need <= m.features or TIERS[m.tier] < floor:
                continue
            if context_tokens > m.context_window or m.context_window < min_context:
                continue
            if context_tokens > c.max_call_tokens * TOKEN_ESTIMATE_SLACK:
                continue
            if m.paid and m.est_cost(max(0, context_tokens - out_tokens), out_tokens) > max_cost_usd:
                continue
            res.append(c)
        return res

    def why_none(self, needs, min_tier, context_tokens, max_cost_usd, cands=None) -> dict:
        """Which constraint kills every candidate, and the closest model."""
        cands = cands if cands is not None else self.candidates()
        need = set(needs or [])
        steps = [
            ("needs", lambda m: need <= m.features),
            ("min_tier", lambda m: TIERS[m.tier] >= TIERS[min_tier]),
            ("context_tokens", lambda m: context_tokens <= m.context_window),
            ("tokens_per_minute", lambda m: context_tokens <= roomiest[m.name] * TOKEN_ESTIMATE_SLACK),
            ("max_cost_usd", lambda m: not m.paid or m.est_cost(context_tokens, 0) <= max_cost_usd),
        ]
        pool = list({c.model.name: c.model for c in cands}.values())
        roomiest = {}
        for c in cands:
            roomiest[c.model.name] = max(roomiest.get(c.model.name, 0), c.max_call_tokens)
        for name, ok in steps:
            nxt = [m for m in pool if ok(m)]
            if not nxt:
                closest = max(pool, key=lambda m: (len(need & m.features), m.context_window), default=None)
                return {"failed_constraint": name, "closest_model": closest.name if closest else None,
                        "detail": _detail(name, need, min_tier, context_tokens, closest)}
            pool = nxt
        return {"failed_constraint": None, "closest_model": None, "detail": ""}

    def missing_keys(self, env=os.environ) -> dict:
        """Declared upstreams that cannot run: name -> the environment variables that would supply the key."""
        accts = {n: self.accounts[f"up:{n}"] for n in self.upstreams}
        return {n: list(a.key_env) for n, a in accts.items() if not a.key_optional and not a.api_key(env)}

    def data_policy(self, provider: str) -> dict:
        """Declared (not verified) data handling of a provider: {trains_on_inputs: true|false|"unknown", retention}."""
        d = (self.providers.get(provider) or {}).get("data_policy") or {}
        return {"trains_on_inputs": d.get("trains_on_inputs", "unknown"), "retention": d.get("retention")}

    def filter_reason(self, f: dict, cand) -> str | None:
        """Why the task filters {providers, exclude_providers, models, exclude_models, data} rule this candidate out, or None.
        Upstream (HTTP) pseudo-models are exempt: such a task names its upstream explicitly."""
        if not f or cand.model.kind != "llm":
            return None
        p = cand.model.provider
        if f.get("providers") is not None and p not in f["providers"]:
            return "provider_not_allowed"
        if p in (f.get("exclude_providers") or ()):
            return "provider_not_allowed"
        if f.get("models") is not None and cand.model.name not in f["models"] or cand.model.name in f.get("exclude_models", ()):
            return "model_not_allowed"
        if f.get("data") == "no_training" and self.data_policy(p)["trains_on_inputs"] is not False:
            return "data_policy"       # fail closed: 'unknown' is not admitted
        return None

    def filter_why(self, f: dict, capable: list) -> dict:
        """When the filters leave nothing of `capable`: which filter removed the last candidate."""
        const = {"provider_not_allowed": "providers", "model_not_allowed": "models", "data_policy": "data"}
        pool = list(capable)
        for reason in ("provider_not_allowed", "model_not_allowed", "data_policy"):
            nxt = [c for c in pool if self.filter_reason(_only(f, reason), c) is None]
            if not nxt:
                closest = pool[0].model.name if pool else None
                return {"failed_constraint": const[reason], "reason": reason, "closest_model": closest,
                        "detail": _filter_detail(reason, f, closest)}
            pool = nxt
        return {"failed_constraint": None, "reason": None, "closest_model": None, "detail": ""}

    def cheapest_tier(self, cands: list) -> int:
        return min((TIERS[c.model.tier] for c in cands), default=0)


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


class _Env(dict):
    def __init__(self, env):
        self._env = env

    def __missing__(self, k):
        return self._env.get(k, "")


def _only(f, reason):
    """The filter set restricted to one reason, so filters can be peeled off in a fixed order."""
    if reason == "provider_not_allowed":
        return {"providers": f.get("providers"), "exclude_providers": f.get("exclude_providers")}
    if reason == "model_not_allowed":
        return {"models": f.get("models"), "exclude_models": f.get("exclude_models", ())}
    return {"data": f.get("data")}


def _filter_detail(reason, f, closest):
    if reason == "provider_not_allowed":
        return (f"providers allow-list {f.get('providers')} / deny-list {f.get('exclude_providers')} leave none "
                f"of the capable models; closest excluded: {closest}")
    if reason == "model_not_allowed":
        return (f"models {f.get('models') or 'all'} without {f.get('exclude_models') or 'exceptions'} leave none capable of this task; "
                f"closest excluded: {closest}")
    return ("data: no_training admits only providers declared trains_on_inputs=false; the capable providers are "
            f"declared true or unknown (closest excluded: {closest}). Use data: any to admit them")


def _detail(name, need, min_tier, ctx, closest):
    if closest is None:
        return "no model has a configured key"
    if name == "needs":
        return f"no model offers all of {sorted(need)}; closest {closest.name} has {sorted(closest.features)}"
    if name == "min_tier":
        return f"no model reaches tier {min_tier}"
    if name == "context_tokens":
        return f"{ctx} tokens exceed every context window (largest {closest.context_window})"
    if name == "tokens_per_minute":
        return f"one call of {ctx} tokens is over the token limit of every model that is otherwise suitable; split the input"
    return "every eligible model is paid and max_cost_usd is too low"


def load(path: str = None) -> Registry:
    with open(path or DEFAULT_PATH) as f:
        raw = json.load(f)
    accounts = {
        n: Account(n, a["provider"], tuple(a["key_env"]), tuple(Rule.parse(r) for r in a.get("limits", [])),
                   a.get("max_concurrency", 1), credit_prices=a.get("credits_per_m_tokens", {}), key_optional=a.get("key_optional", False),
                   claim=a.get("claim"), ignore_headers=a.get("ignore_headers", False))
        for n, a in raw["accounts"].items()
    }
    models = {}
    for n, m in raw["models"].items():
        bad = [a for a in m["accounts"] if a not in accounts]
        if bad:
            raise ValueError(f"model {n}: unknown account {bad}")
        if m["tier"] not in TIERS:
            raise ValueError(f"model {n}: unknown tier {m['tier']!r}")
        feats = set(m.get("features", ["text"]))
        if "text" in feats:
            feats.add("json")  # delivered by Intello: schema validation + one retry
        models[n] = Model(n, m["provider"], m["model"], m["tier"], int(m["context_window"]),
                          int(m.get("max_output_tokens") or 4096), frozenset(feats), tuple(m["accounts"]),
                          tuple(Rule.parse(r) for r in m.get("limits", [])), {**raw["providers"][m["provider"]].get("request_defaults", {}), **m.get("request_defaults", {})},
                          float(m.get("cost_per_1k_input", 0)), float(m.get("cost_per_1k_output", 0)),
                          json_mode=bool(m.get("json_mode", False)), probation=bool(m.get("probation", False)), quota_of=m.get("quota_of"),
                          until=m.get("until", "9999"))
        other = raw["models"].get(m.get("quota_of") or n)
        if not other or other["provider"] != m["provider"]:
            raise ValueError(f"model {n}: quota_of {m['quota_of']!r} is not a model of the same provider")
    upstreams = {}
    for n, u in raw.get("upstreams", {}).items():
        acct = Account(f"up:{n}", "http", tuple(u.get("auth", {}).get("env", [])),
                       tuple(Rule.parse(r) for r in u.get("limits", [])), u.get("max_concurrency", 2),
                       key_optional=not u.get("key_required", False))
        accounts[acct.name] = acct
        models[acct.name] = Model(acct.name, "http", n, "lite", 10**9, 0, frozenset({f"upstream:{n}"}),
                                  (acct.name,), (), {}, 0.0, 0.0, "http")
        upstreams[n] = u
    return Registry(models, accounts, raw["providers"], raw.get("defaults", {}), upstreams)
