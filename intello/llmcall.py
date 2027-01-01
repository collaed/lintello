"""One OpenAI-compatible chat call that keeps the response headers.

Every provider in the registry exposes /chat/completions, so a single httpx call
replaces the per-provider SDKs and lets the quota gate see rate-limit headers
(on errors too).
"""
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from .quota import parse_duration


@dataclass
class CallResult:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    headers: dict = field(default_factory=dict)
    cut: bool = False        # the provider stopped at max_tokens


class ProviderError(Exception):
    """kind: rate_limit | context_overflow | too_large (one request over the per-minute token limit) | auth (401/402/403) | model_gone (404/410) | no_quota (429 with a zero limit) | no_access (403 for this model only) | content_refused (403 for this text) | server | client | network"""

    def __init__(self, kind, status=0, message="", retry_after=None, headers=None, daily_limit=None, account=False):
        super().__init__(f"{kind} ({status}): {message}")
        self.kind, self.status, self.message = kind, status, message
        self.retry_after, self.headers = retry_after, headers or {}
        self.daily_limit = daily_limit      # requests per day, when a 429 says that this is the limit that was reached
        self.account = account              # a 429 for all models of the account together


_OVERFLOW = ("context length", "context_length", "maximum context", "too long", "too many tokens",
             "reduce the length", "exceeds the context", "token limit")


_SHARED = re.compile(r'Rate limit exceeded: free-models-per-.*?"X-RateLimit-Reset":\s*"?(\d{13})\b', re.S)

# a licence to accept, a gated or restricted model
_MODEL_403 = re.compile(r"model agreement|model requires|(this|the) model|access (to )?(the )?(model|@)|gated")


_REFUSED = re.compile(r"policy_violation|content[_ ]policy|roleplay")


_GONE = ("no longer available", "not found", "does not exist", "deprecated", "decommission", "has been removed",
         "retired", "unknown model")


def auth_hold_seconds(e: "ProviderError") -> int:
    """How long to park an account after an auth-type failure: no credit (402) will not fix itself within the hour."""
    return 86400 if e.status == 402 else 3600


def retry_after(h: dict) -> float | None:
    """The provider's wait. The reset headers count only for the limit that is exhausted: `reset-requests` alone can be
    the time until the daily limit is completely full again, hours away while calls are still free."""
    ra = parse_duration(h.get("retry-after"))
    if ra is not None:
        return max(ra, 1.0)
    for unit in ("requests", "tokens"):
        if h.get(f"x-ratelimit-remaining-{unit}") in ("0", "0.0"):
            return parse_duration(h.get(f"x-ratelimit-reset-{unit}"))
    return None


# Google names the limit and the wait in the body, not in headers
_DAILY = re.compile(r'RequestsPerDay[^"]*"[^\]]{0,400}?"quotaValue":\s*"(\d+)"')
_DELAY = re.compile(r'"retryDelay":\s*"([\d.]+)s"')


_RESETS = re.compile(r"resets at (\d{4}-\d\d-\d\d)[ t](\d\d:\d\d)(?::\d\d)? ?utc")      # Munito: "It resets at 2026-12-27 00:00 UTC"


# Cloudflare documents a reset at 00:00 UTC, but seems to count the last 24 hours: it refused twice just after midnight
# (3,454 and 5,532 neurons in the new day, about 12,000 in 24 hours) and never below 10,000 in 24 hours
CLOUDFLARE_WAIT_S = 1800


def stated_reset(body: str, now: float) -> float | None:
    """The time (epoch) at which a used-up daily limit is worth asking again: as the refusal says, where it says so."""
    if "daily free allocation" in body.lower():              # Cloudflare 3036
        return now + CLOUDFLARE_WAIT_S
    if _DAILY.search(body) and _DELAY.search(body):          # Google
        return now + float(_DELAY.search(body)[1])
    m = _RESETS.search(body.lower())
    return datetime.fromisoformat(f"{m[1]}T{m[2]}+00:00").timestamp() if m else None


def classify(status: int, body: str, headers: dict) -> ProviderError:
    low = body.lower()
    h = {k.lower(): v for k, v in headers.items()}
    ra = retry_after(h)
    msg = body[:300]
    if (status == 413 or status == 429 and "request too large" in low) and "per minute" in low:     # fits the model, never this account's rate limit
        return ProviderError("too_large", status, msg, None, h)
    if status == 429 and not ra and "limit: 0" in low:   # the model has no free quota at all: waiting will not help
        return ProviderError("no_quota", status, msg, None, h)
    if status == 429 and "daily free allocation" in low:      # Cloudflare 3036, no header
        ra = CLOUDFLARE_WAIT_S
    shared = _SHARED.search(body) if status == 429 else None   # OpenRouter: one limit for all free models, reset in ms
    if shared:
        return ProviderError("rate_limit", status, msg, max(int(shared.group(1)) / 1000 - time.time(), 1.0), h, account=True)
    if status == 429:
        delay, daily = _DELAY.search(body), _DAILY.search(body)
        if ra is None and delay:
            ra = max(float(delay.group(1)), 1.0)
        return ProviderError("rate_limit", status, msg, ra, h, daily_limit=int(daily.group(1)) if daily and delay else None)
    if status == 403 and _MODEL_403.search(low):   # this model is closed to the account; its other models are fine
        return ProviderError("no_access", status, msg, None, h)
    if status == 401 and "paid_model_auth_required" in low:   # Kilo, about a free model, gone minutes later: not our key
        return ProviderError("server", status, msg, ra, h)
    if status == 403 and "model_unavailable_for_account" in low:      # Token Harbor, after too many calls at once
        return ProviderError("rate_limit", status, msg, 3600, h)
    if status == 403 and _REFUSED.search(low):      # this text, not our key
        return ProviderError("content_refused", status, msg, None, h)
    if status in (401, 402, 403):   # bad key, or no credit (402): the whole account is unusable for now
        return ProviderError("auth", status, msg, None, h)
    if status in (400, 413, 422) and any(t in low for t in _OVERFLOW):
        return ProviderError("context_overflow", status, msg, None, h)
    if status in (404, 410) and any(t in low for t in _GONE):   # the model itself is gone, not this request
        return ProviderError("model_gone", status, msg, None, h)
    if status >= 500:
        return ProviderError("server", status, msg, ra, h)
    return ProviderError("client", status, msg, None, h)


async def chat(base_url: str, api_key: str, model_id: str, messages: list, max_tokens: int,
               defaults: dict | None = None, timeout: float = 120, transport=None) -> CallResult:
    body = {"model": model_id, "messages": messages, "max_tokens": max_tokens, **(defaults or {})}
    headers = {**({"Authorization": f"Bearer {api_key}"} if api_key else {}), "Content-Type": "application/json"}
    if "openrouter" in base_url:
        headers["HTTP-Referer"] = os.environ.get("INTELLO_URL", "https://github.com/collaed/lintello")
        headers["X-Title"] = "Intello"
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as c:
            r = await c.post(base_url.rstrip("/") + "/chat/completions", json=body, headers=headers)
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise ProviderError("network", 0, type(e).__name__)
    if r.status_code != 200:
        raise classify(r.status_code, r.text, dict(r.headers))
    data = r.json()
    try:
        text = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        raise ProviderError("server", 200, "malformed response", None, dict(r.headers))
    u = data.get("usage") or {}
    return CallResult(text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dict(r.headers),
                      str(data["choices"][0].get("finish_reason")).lower() in ("length", "max_tokens"))
