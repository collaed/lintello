"""Model discovery — list every model each configured provider offers, normalised.

    python -m intello.discover [out.json]

Reads API keys from the environment only, calls each provider's *list models*
endpoint (read-only, no completion quota used) and writes one record per
text-capable model. Feature provenance is kept per model: ``listing`` means the
provider said so, ``inferred`` means we guessed from the model id or the API
family (check those before relying on them; ``/api/v1/quota`` header sync and
the first real call will confirm).
"""
import json
import os
import sys

import httpx

# provider -> (env var, list URL, auth style)
SOURCES = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/models", "bearer"),
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/models", "bearer"),
    "nvidia": ("NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1/models", "bearer"),
    "mistral": ("MISTRAL_API_KEY", "https://api.mistral.ai/v1/models", "bearer"),
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com/models", "bearer"),
    "xai": ("XAI_API_KEY", "https://api.x.ai/v1/models", "bearer"),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1/models", "bearer"),
    "nanogpt": ("NANOGPT_API_KEY", "https://nano-gpt.com/api/v1/models?detailed=true", "bearer"),
    "cohere": ("COHERE_API_KEY", "https://api.cohere.com/v1/models?page_size=100", "bearer"),
    "google": ("GOOGLE_API_KEY", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", "gquery"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/models?limit=100", "anthropic"),
    "cloudflare": ("CLOUDFLARE_API_KEY", "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/models/search?per_page=100", "bearer"),
    "munito": ("MUNITO_API_KEY", "https://api.munito.ai/inference/v1/models", "bearer"),
    "kilo": ("", "https://ai-gateway.kilo.ai/api/v1/models", "none"),
}

# Providers whose own free allotment applies (still subject to account limits).
FREE_TIER_PROVIDERS = {"groq", "google", "cloudflare", "mistral", "cohere", "nvidia"}

NON_CHAT = ("embed", "rerank", "whisper", "tts", "transcribe", "orpheus", "moderation", "guard",
            "image", "imagine", "video", "realtime", "audio", "live", "detector", "clip", "parse",
            "gliner", "calibration", "decision", "aqa", "robotics", "veo", "imagen", "lyria", "nanobanana")


def _is_chat(model_id: str) -> bool:
    low = model_id.lower()
    return not any(t in low for t in NON_CHAT)


def _rec(provider, mid, *, name=None, context=None, max_out=None, inputs=("text",), reasoning=None,
         tools=None, json_mode=None, price_in=None, price_out=None, free=None, note="", account=None):
    feats = {"text"}
    prov = {}
    if "image" in inputs:
        feats.add("vision")
    for flag, label in ((reasoning, "reasoning"), (tools, "tools"), (json_mode, "json")):
        if flag is None:
            prov[label] = "inferred"
        elif flag:
            feats.add(label)
            prov[label] = "listing"
        else:
            prov[label] = "listing"
    return {
        "provider": provider, "id": mid, "name": name or mid, "context_window": context,
        "max_output_tokens": max_out, "features": sorted(feats), "feature_provenance": prov,
        "cost_per_1k_input": price_in, "cost_per_1k_output": price_out,
        "free": bool(free) if free is not None else None, "note": note,
    }


def _per_m(v):  # USD per million tokens -> per 1k
    return None if v is None else round(float(v) / 1000, 8)


def parse_groq(d):
    for m in d["data"]:
        if "text" in m.get("output_modalities", ["text"]) and m["output_modalities"] == ["text"] and _is_chat(m["id"]):
            yield _rec("groq", m["id"], name=m.get("name"), context=m.get("context_window"),
                       max_out=m.get("max_completion_tokens"), inputs=m.get("input_modalities", ["text"]),
                       free=True)


def parse_openrouter(d):
    for m in d["data"]:
        if m.get("architecture", {}).get("output_modalities") != ["text"] or not _is_chat(m["id"]):
            continue
        p, sp = m.get("pricing", {}), m.get("supported_parameters", [])
        pi, po = float(p.get("prompt", 0) or 0) * 1000, float(p.get("completion", 0) or 0) * 1000
        if pi < 0 or po < 0:  # dynamic-priced routers report -1
            continue
        yield _rec("openrouter", m["id"], name=m.get("name"), context=m.get("context_length"),
                   max_out=(m.get("top_provider") or {}).get("max_completion_tokens"),
                   inputs=m["architecture"].get("input_modalities", ["text"]),
                   reasoning="reasoning" in sp, tools="tools" in sp,
                   json_mode=("response_format" in sp or "structured_outputs" in sp),
                   price_in=pi, price_out=po, free=(pi == 0 and po == 0))


def parse_kilo(d):
    for m in d["data"]:
        if m["architecture"]["output_modalities"] == ["text"] and _is_chat(m["id"]):
            yield _rec("kilo", m["id"], name=m.get("name"), context=m.get("context_length"),
                       inputs=m["architecture"].get("input_modalities", ["text"]), free=bool(m.get("isFree")))


def parse_nanogpt(d):
    for m in d["data"]:
        if m.get("architecture", {}).get("output_modalities") != ["text"] or not _is_chat(m["id"]):
            continue
        c, p = m.get("capabilities", {}), m.get("pricing", {})
        scale = 1000 if p.get("unit") == "per_million_tokens" else 1
        yield _rec("nanogpt", m["id"], name=m.get("name"), context=m.get("context_length"),
                   max_out=m.get("max_output_tokens"),
                   inputs=m["architecture"].get("input_modalities", ["text"]),
                   reasoning=c.get("reasoning"), tools=c.get("tool_calling"), json_mode=c.get("structured_output"),
                   price_in=_per_m(p.get("prompt")) if scale == 1000 else p.get("prompt"),
                   price_out=_per_m(p.get("completion")) if scale == 1000 else p.get("completion"),
                   free=False, note="pay-per-use")


def parse_mistral(d):
    for m in d["data"]:
        c = m.get("capabilities", {})
        if not c.get("completion_chat") or not _is_chat(m["id"]):
            continue
        yield _rec("mistral", m["id"], name=m.get("name"), context=m.get("max_context_length"),
                   inputs=("text", "image") if c.get("vision") else ("text",),
                   reasoning=c.get("reasoning"), tools=c.get("function_calling"), free=True)


def parse_cohere(d):
    for m in d["models"]:
        if "chat" in m.get("endpoints", []) and _is_chat(m["name"]):
            vis = "vision" in m["name"]
            yield _rec("cohere", m["name"], context=m.get("context_length"),
                       inputs=("text", "image") if vis else ("text",),
                       reasoning="reasoning" in m["name"], free=True, note="trial key")


def parse_google(d):
    for m in d["models"]:
        mid = m["name"].split("/", 1)[1]
        if "generateContent" not in m.get("supportedGenerationMethods", []) or not _is_chat(mid):
            continue
        yield _rec("google", mid, name=m.get("displayName"), context=m.get("inputTokenLimit"),
                   max_out=m.get("outputTokenLimit"), inputs=("text", "image"), free=True,
                   note="vision/json inferred from the Gemini family")


def parse_cloudflare(d):
    for m in d["result"]:
        if m["task"]["name"] != "Text Generation":
            continue
        pr = {p["property_id"]: p["value"] for p in m["properties"]}
        price = pr.get("price") or []
        pin = next((x["price"] for x in price if "input" in x["unit"]), None)
        pout = next((x["price"] for x in price if "output" in x["unit"]), None)
        paid_only = pr.get("require_workers_paid") == "true"
        yield _rec("cloudflare", m["name"], context=int(pr.get("context_window", 0)) or None,
                   inputs=("text", "image") if pr.get("vision") == "true" else ("text",),
                   reasoning=pr.get("reasoning") == "true", tools=pr.get("function_calling") == "true",
                   price_in=pin and pin / 1000, price_out=pout and pout / 1000,
                   free=not paid_only, note="requires paid Workers plan" if paid_only else "10k neurons/day free")


def parse_xai(d):
    for m in d["data"]:
        if "imagine" in m["id"] or "multi-agent" in m["id"]:
            continue
        # xAI quotes 1e-4 USD per million tokens (12500 = $1.25/M) -> per 1k = x / 1e7
        yield _rec("xai", m["id"], context=m.get("context_length"), inputs=("text", "image"),
                   reasoning=bool(m.get("capabilities", {}).get("reasoning_effort")),
                   price_in=(m.get("prompt_text_token_price") or 0) / 1e7 or None,
                   price_out=(m.get("completion_text_token_price") or 0) / 1e7 or None,
                   free=False, note="credit-based; price fields need verification")


def parse_ids_only(provider, free=False, note=""):
    def _p(d):
        for m in d["data"]:
            if _is_chat(m["id"]):
                yield _rec(provider, m["id"], free=free, note=note or "listing gives no context/pricing")
    return _p


PARSERS = {
    "groq": parse_groq, "openrouter": parse_openrouter, "nanogpt": parse_nanogpt,
    "mistral": parse_mistral, "cohere": parse_cohere, "google": parse_google,
    "cloudflare": parse_cloudflare, "xai": parse_xai,
    "nvidia": parse_ids_only("nvidia", free=True, note="listing gives no context; verify before enabling"),
    "munito": parse_ids_only("munito", free=True, note="listing gives no context or price; verify before enabling"),
    "kilo": parse_kilo,
    "deepseek": parse_ids_only("deepseek"), "openai": parse_ids_only("openai"),
    "anthropic": lambda d: ({"provider": "anthropic", "id": m["id"], "name": m.get("display_name", m["id"]),
                             "context_window": None, "max_output_tokens": None, "features": ["text", "vision"],
                             "feature_provenance": {}, "cost_per_1k_input": None, "cost_per_1k_output": None,
                             "free": False, "note": ""} for m in d["data"]),
}


def discover(env=os.environ) -> dict:
    models, status = [], {}
    for provider, (var, url, auth) in SOURCES.items():
        key = env.get(var, "")
        if not key and auth != "none":
            status[provider] = "no key"
            continue
        headers = {"Authorization": f"Bearer {key}"} if auth == "bearer" else {}
        if auth == "anthropic":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        if auth == "gquery":
            headers["x-goog-api-key"] = key
        try:
            r = httpx.get(url.format(**env), headers=headers, timeout=30)
            if r.status_code != 200:
                status[provider] = f"HTTP {r.status_code}"
                continue
            found = list(PARSERS[provider](r.json()))
        except Exception as e:  # network or schema drift: report, keep going
            status[provider] = f"error: {type(e).__name__}"
            continue
        for rec in found:
            if rec["free"] is None:
                rec["free"] = provider in FREE_TIER_PROVIDERS
        models.extend(found)
        status[provider] = f"{len(found)} chat models"
    return {"status": status, "models": models}


if __name__ == "__main__":
    out = discover()
    path = sys.argv[1] if len(sys.argv) > 1 else "config/models.discovered.json"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for p, s in out["status"].items():
        print(f"{p:11} {s}")
