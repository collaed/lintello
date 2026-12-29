"""Public lists of free LLM APIs, read once a day by the custodian to learn about providers we do not use yet.

https://github.com/amardeeplakshkar/awesome-free-llm-apis is one README that many people edit;
https://github.com/open-free-llm-api/awesome-freellm-apis calls the models itself every few days and says how many
answered; the GitHub topic shows new lists. What they say is a lead for a person to follow, never configuration:
nothing here adds a provider or sends a request to an address in them.
"""
import json
import re
from urllib.parse import urlsplit

import httpx

URL = "https://raw.githubusercontent.com/amardeeplakshkar/awesome-free-llm-apis/main/README.md"
TESTED_URL = "https://raw.githubusercontent.com/open-free-llm-api/awesome-freellm-apis/HEAD/status.json"
TOPIC_URL = "https://api.github.com/search/repositories?q=topic:free-llm-models&per_page=100"
HEAD = re.compile(r"^\s*### \[([^\]]+)\]\((\S+?)\)", re.M)
NO_KEY = re.compile(r"no (?:api )?key\b|without an? (?:api )?key|keyless|anonymous|zero[- ]sign-?up", re.I)
FIELDS = ("api", "models", "limits", "no_key")


def fetch(url: str) -> str:
    r = httpx.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def _row(block: str, name: str) -> str:
    m = re.search(rf"^\s*\| \*\*{name}\*\* \|(.*)\|\s*$", block, re.M)
    return re.sub(r"\[[^\]]*\]\((\S+?)\)", r"\1", m.group(1)).strip()[:400] if m else ""


def parse(text: str) -> dict:
    out, heads = {}, list(HEAD.finditer(text))
    for h, nxt in zip(heads, heads[1:] + [None]):
        block = re.split(r"^\s*## ", text[h.end():nxt.start() if nxt else len(text)], maxsplit=1, flags=re.M)[0]
        models = _row(block, "Free Models")
        if not models:
            continue
        api = re.search(r"https://[^\s`)]+", _row(block, "OpenAI Compat"))
        lead = re.search(r"^\s*> (.*)$", block, re.M)
        about = " ".join((lead.group(1) if lead else "", _row(block, "OpenAI Compat"), _row(block, "Rate Limits")))
        out[h.group(1)] = {"url": h.group(2), "api": api.group(0) if api else None, "models": models,
                           "limits": _row(block, "Rate Limits"), "no_key": bool(NO_KEY.search(about))}
    return out


def parse_tested(text: str) -> dict:
    return {p["provider"]: {"url": p["api_key_url"], "api": p["base_url"], "models": "", "limits": (p["tagline"] or "")[:400],
                            "no_key": bool(NO_KEY.search(p["tagline"] or "")),
                            "answered": f"{p['probe_ok']} of {p['free_models_count'] - p['probe_untested']}"}
            for p in json.loads(text).get("providers", [])}


def parse_topic(text: str) -> dict:
    return {r["full_name"]: {"url": r["html_url"], "api": None, "models": (r["description"] or "")[:400], "limits": "", "no_key": False}
            for r in json.loads(text).get("items", [])}


LISTS = {"public_list": (URL, parse), "tested_list": (TESTED_URL, parse_tested), "topic": (TOPIC_URL, parse_topic)}


def compare(old: dict, new: dict) -> dict:
    """What a person should look at. Without an earlier reading there is nothing to compare with."""
    changed = [{"name": n, **{f: [old[n][f], new[n][f]] for f in FIELDS if old[n][f] != new[n][f]}} for n in new if n in old]
    return {"status": f"{len(new)} providers", "new": [n for n in new if old and n not in old],
            "changed": [c for c in changed if len(c) > 1], "gone": [n for n in old if n not in new]}


def used(name: str, e: dict, providers: dict) -> bool:
    host = urlsplit(e["api"] or "").hostname
    return any(p in name.lower() or (host and host == urlsplit(d["base_url"]).hostname) for p, d in providers.items())
