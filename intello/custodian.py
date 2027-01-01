"""Custodian: a daily review of what every provider offers, so the registry follows the market without a person.

It lists each provider's models (read-only calls, no completion quota) and compares them with the registry:

  new free model      added on probation: clients meet it only after a canary has passed (canary.py)
  free -> paid        disabled at once, enabled again if it becomes free again
  no longer listed    reported only; a listing can be incomplete, and the canary decides whether the model still works
  context changed     reported only

It also reads public lists of free LLM APIs (freelist.py) and reports what is new there; it never acts on it.

What it adds is deliberately modest: tier at most "medium" (a name proves nothing about quality; a person or the ledger
can promote it), the tightest limits known for that provider, and few models per provider per day, because every model
costs one canary call a day. A model it added that stays blocked for a week is dropped and not retried for a month.
Curated entries in config/models.json are never changed; the additions live in models.auto.json next to the databases.
"""
import asyncio
import json
import os
import re

from . import discover, freelist
from .log import log
from .registry import Model, Rule

EVERY_S = float(os.environ.get("INTELLO_CUSTODIAN_HOURS", "24")) * 3600     # 0 = off
RETRY_S = 3600                   # after a run in which no provider answered
MAX_NEW_PER_RUN, MAX_AUTO = 4, 12          # per provider
MIN_CONTEXT = 8000
REPORT_ONLY = ("kilo",)          # one allowance for all its models: another model adds no calls
DROP_AFTER_S, FORGET_AFTER_S = 7 * 86400, 30 * 86400
SUFFIX = {"groq": "@groq", "openrouter": "@or", "cloudflare": "@cf"}
SKIP = re.compile(r"preview|customtools|computer-use|deep-research|antigravity|experimental|-exp\b|-\d{3}$|lora|uncensored|guard|-fim\b|vibe|toolcall|/(auto|free)$|/(clairic|clef)\b", re.I)


def wanted(rec: dict) -> bool:
    if not rec["free"] or (rec["context_window"] or 0) < MIN_CONTEXT or SKIP.search(rec["id"]):
        return False
    # aliases: Mistral lists every model several times and we use its -latest names; elsewhere -latest is the duplicate
    return rec["id"].removesuffix(":free").endswith("-latest") == (rec["provider"] == "mistral")


def guess_tier(model_id: str) -> str:
    low = model_id.lower()
    size = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)b\b", low)
    if size:
        return "lite" if float(size.group(1)) < 14 else "medium"
    return "lite" if re.search(r"(?<![a-z])(lite|mini(?!max)|nano|micro|tiny|small)", low) else "medium"


def short_name(rec: dict) -> str:
    return rec["id"].split("/")[-1].removesuffix(":free") + SUFFIX.get(rec["provider"], "")


class Custodian:
    def __init__(self, registry, gate, canary, path: str, lister=discover.discover, every_s: float = EVERY_S,
                 directory=freelist.fetch):
        self.reg, self.gate, self.canary, self.path = registry, gate, canary, path
        self.lister, self.every_s, self.directory = lister, every_s, directory
        self.steward = None              # a strong model that reviews the measurements (steward.py)
        self.examiner = None             # measures what a model can do (exam.py)
        self.curated = {n for n, m in registry.models.items() if m.kind == "llm"}
        self.st = {"last_run": 0, "next_run": 0, "added": {}, "disabled": {}, "rejected": {}, "history": [], **{k: {} for k in freelist.LISTS}, "listed": {}}
        if os.path.exists(path):
            with open(path) as f:
                self.st.update(json.load(f))
        for name, a in list(self.st["added"].items()):
            if name in self.reg.models or SKIP.search(a["spec"]["model"]):     # curated by a person since, or ruled out
                del self.st["added"][name]
            else:
                self._install(name, a["spec"])
        self.canary.disabled = self.st["disabled"]

    # ---- registry side ---------------------------------------------------
    def _install(self, name: str, s: dict):
        self.reg.models[name] = Model(
            name, s["provider"], s["model"], s["tier"], s["context_window"], s["max_output_tokens"],
            frozenset(s["features"]) | {"text", "json"}, tuple(a for a in s["accounts"] if a in self.reg.accounts),
            tuple(Rule.parse(r) for r in s["limits"]),
            dict(self.reg.providers[s["provider"]].get("request_defaults", {})), 0.0, 0.0, probation=True)

    def _limits(self, provider: str, raw: dict) -> list:
        """The tightest limits of a curated model of this provider; account-wide limits apply on top anyway."""
        own = [m["limits"] for m in raw["models"].values() if m["provider"] == provider and m.get("limits")]
        return min(own, key=lambda ls: min((r["amount"] for r in ls if r.get("unit", "requests") == "requests"
                                            and "amount" in r), default=1e9), default=[])

    # ---- the review --------------------------------------------------------
    def review(self, found: dict, raw: dict, now: float) -> dict:
        rep = {"at": now, "providers": {}, "added": [], "dropped": [], "now_paid": [], "free_again": [],
               "not_listed": [], "context_changed": [], "new_listed": {}}
        by_prov = {}
        for r in found["models"]:
            by_prov.setdefault(r["provider"], {})[r["id"]] = r
        accounts = {}
        for a in self.reg.accounts.values():
            if a.api_key(self.gate.env) or a.key_optional:
                accounts.setdefault(a.provider, []).append(a.name)
        for prov, accts in accounts.items():
            if prov not in self.reg.providers:
                continue
            rep["providers"][prov] = found["status"].get(prov, "not covered")
            listed = by_prov.get(prov)
            if not listed:                         # listing failed or empty: conclude nothing about this provider
                continue
            known = {m.model_id: m for m in self.reg.models.values() if m.provider == prov}
            free, before = sorted(mid for mid, r in listed.items() if r["free"]), self.st["listed"].get(prov)
            if before is not None and (new := [mid for mid in free if mid not in known and mid not in before]):
                rep["new_listed"][prov] = new          # also what is not added below: for a person to look at
            self.st["listed"][prov] = free
            for mid, m in known.items():
                r = listed.get(mid)
                if r is None:
                    rep["not_listed"].append(m.name)
                elif not r["free"] and not m.paid and m.name not in self.st["disabled"]:
                    self.st["disabled"][m.name] = "no_longer_free"
                    rep["now_paid"].append(m.name)
                elif r["free"] and self.st["disabled"].pop(m.name, None):
                    rep["free_again"].append(m.name)
                if r and r["context_window"] and r["context_window"] != m.context_window:
                    rep["context_changed"].append({"model": m.name, "registry": m.context_window, "listed": r["context_window"]})
            autos = sum(1 for a in self.st["added"].values() if a["spec"]["provider"] == prov)
            # a provider may go on listing a model it has retired: what a canary has rejected is not new
            fresh = [r for mid, r in listed.items() if mid not in known and wanted(r)
                     and not self.canary.rejected([f"{a}/{short_name(r)}" for a in accts])
                     and now - self.st["rejected"].get(f"{prov}/{mid}", 0) > FORGET_AFTER_S]
            fresh.sort(key=lambda r: (-r["context_window"], r["id"]))
            for r in fresh[:0 if prov in REPORT_ONLY else max(0, min(MAX_NEW_PER_RUN, MAX_AUTO - autos))]:
                name = short_name(r)
                if name in self.reg.models:
                    continue
                spec = {"provider": prov, "model": r["id"], "tier": guess_tier(r["id"]), "accounts": accts,
                        "context_window": r["context_window"], "max_output_tokens": r["max_output_tokens"] or 4096,
                        "features": r["features"], "limits": self._limits(prov, raw)}
                self.st["added"][name] = {"spec": spec, "at": now}
                self._install(name, spec)
                rep["added"].append(name)
        self._drop_failures(rep, now)
        return rep

    def _drop_failures(self, rep, now):
        for name, a in list(self.st["added"].items()):
            cands = [c for c in self.reg.candidates(self.gate.env) if c.model.name == name]
            passed = any((self.canary.state(c) or {}).get("ok") for c in cands)
            if passed:
                a["last_ok"] = now
            elif now - a.get("last_ok", a["at"]) > DROP_AFTER_S:
                self.forget(name, now)
                rep["dropped"].append(name)

    # ---- changes to what it added, also used by the steward -----------------
    def forget(self, name: str, now: float):
        spec = self.st["added"][name]["spec"]
        self.st["rejected"][f"{spec['provider']}/{spec['model']}"] = now
        del self.st["added"][name], self.reg.models[name]

    def set_tier(self, name: str, tier: str):
        self.st["added"][name]["spec"]["tier"] = tier
        self._install(name, self.st["added"][name]["spec"])

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.st, f, indent=1)
        os.replace(tmp, self.path)

    async def _read_list(self, name: str) -> dict:
        old, (url, parse) = self.st[name], freelist.LISTS[name]
        try:
            new = parse(await asyncio.to_thread(self.directory, url))
        except Exception as e:                     # whatever it is, the review of our own providers must go on
            return {"status": f"failed: {type(e).__name__}", "new": [], "changed": [], "gone": []}
        if len(new) <= len(old) / 2:               # an error page or a new layout, not a mass closure
            return {"status": f"failed: {len(new)} entries found, {len(old)} before", "new": [], "changed": [], "gone": []}
        self.st[name] = new
        return freelist.compare(old, new)

    async def run(self, now: float | None = None) -> dict:
        now = self.gate.clock() if now is None else now
        found = await asyncio.to_thread(self.lister, self.gate.env)
        rep = self.review(found, self._raw(), now)
        for name in freelist.LISTS:
            rep[name] = await self._read_list(name)
        answered = any("models" in s for s in rep["providers"].values())
        self.st.update(last_run=now, next_run=now + (self.every_s if answered else RETRY_S))
        self.st["history"] = ([rep] + self.st["history"])[:30]
        self.save()
        log.info("custodian: %s", json.dumps({k: rep[k] for k in ("providers", "added", "dropped", "now_paid", "free_again", "new_listed", *freelist.LISTS)}))
        return rep

    async def run_if_due(self):
        if self.every_s > 0 and self.gate.clock() >= self.st["next_run"]:
            await self.run()
        for part in (self.steward, self.examiner):
            if part:
                part.tick()

    @staticmethod
    def _raw() -> dict:
        from .registry import DEFAULT_PATH
        with open(DEFAULT_PATH) as f:
            return json.load(f)

    def report(self) -> dict:
        auto = {}
        for name, a in self.st["added"].items():
            cands = [c for c in self.reg.candidates(self.gate.env) if c.model.name == name]
            auto[name] = {**{k: a["spec"][k] for k in ("provider", "model", "tier", "context_window", "features")},
                          "added_at": a["at"],
                          "accounts": {c.account.name: self.canary.blocked(c) or "in use" for c in cands}}
        lists = {}
        for name, (url, _) in freelist.LISTS.items():
            ours = [n for n, x in self.st[name].items() if name != "topic" and freelist.used(n, x, self.reg.providers)]
            lists[name] = {"source": url, "used_here": ours, "not_used_here": {n: x for n, x in self.st[name].items() if n not in ours}}
        return {**({"steward": self.steward.report()} if self.steward else {}),
                **({"exam": self.examiner.report()} if self.examiner else {}),
                **lists,
                "enabled": self.every_s > 0, "last_run": self.st["last_run"] or None, "next_run": self.st["next_run"] or None,
                "added_by_custodian": auto, "disabled": self.st["disabled"], "rejected": sorted(self.st["rejected"]),
                "history": self.st["history"]}
