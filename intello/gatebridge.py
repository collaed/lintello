"""Lets the legacy synchronous routes (backends.execute) feed the shared quota gate.

Without this, a call made through /v1/chat/completions spends provider budget the queue cannot see.
The bridge maps a legacy LLMProvider to a registry account (same provider and key variable) and
  * records each successful call as `interactive` usage (counts against every account-level rule),
  * stores the provider's remaining-credit headers (lower value wins, see quota.py),
  * holds the model on a 429 for the stated retry-after.
It never raises: bookkeeping must not break a user's request.
"""
from collections import namedtuple

from .log import log
from .llmcall import retry_after
from .quota import parse_duration
from .registry import Candidate

_Mod = namedtuple("_Mod", "name model_id rules", defaults=((),))


class _Shim(namedtuple("_Shim", "account model key quota_model")):
    credits = Candidate.credits


state = {"gate": None, "registry": None}


def install(gate, registry):
    state.update(gate=gate, registry=registry)


def _cand(provider):
    gate, reg = state["gate"], state["registry"]
    if not gate:
        return None
    for a in reg.accounts.values():
        if a.provider == provider.provider.replace("google_cloud", "google") and provider.env_key in a.key_env:
            name = provider.model_id
            m = reg.models.get(name)
            return _Shim(a, _Mod(name, name), f"{a.name}/{name}", m and m.quota_of or name)
    return None


def record_success(provider, tokens: int = 0):
    try:
        c = _cand(provider)
        if c:
            state["gate"].record(c, tokens, "interactive")
            state["gate"].started(c)
            state["gate"].succeeded(c)
    except Exception:
        log.warning("gatebridge.record failed", exc_info=True)


def observe_response(provider, status: int, headers: dict):
    """Called for every provider HTTP response (success or error)."""
    try:
        c = _cand(provider)
        if not c:
            return
        gate = state["gate"]
        gate.observe(c, headers)
        if status == 429 or status >= 500:
            h = {k.lower(): v for k, v in headers.items()}
            gate.failed(c, parse_duration(h.get("retry-after")), str(status))
        if status == 429:
            h = {k.lower(): v for k, v in headers.items()}
            wait = retry_after(h) or 60
            gate.hold(c, gate.clock() + wait, "429")
    except Exception:
        log.warning("gatebridge.observe failed", exc_info=True)


def http_client(provider):
    """httpx client whose response hook reports headers to the gate (for the OpenAI SDK's http_client=)."""
    import httpx

    async def hook(resp):
        observe_response(provider, resp.status_code, dict(resp.headers))
    return httpx.AsyncClient(event_hooks={"response": [hook]}, timeout=60)
