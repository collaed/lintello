"""Lean entrypoint: only the background task queue (no OCR, NLP or writing tools).

    uvicorn intello.taskapp:app --host 0.0.0.0 --port 8100

Meant for running Intello as a small central LAN service. Trusts the LAN by default
(see docs/TASKS.md). Data goes to /data, or to INTELLO_DATA_DIR.
"""
import os

from fastapi import FastAPI

_data = os.environ.get("INTELLO_DATA_DIR")
if _data:
    for var, name in (("TASKS_DB", "tasks.db"), ("QUOTA_DB", "quota.db"), ("PERF_DB", "perf.db")):
        os.environ.setdefault(var, os.path.join(_data, name))

from intello import custodian, gatebridge, perf, quota, registry, tasks, taskworker  # noqa: E402  (after the env defaults)
from intello.routes import task_routes  # noqa: E402

app = FastAPI(title="Intello task queue")
_reg = registry.load()
_gate = quota.Gate(_reg)
_store = tasks.TaskStore(_reg, _gate)
_perf = perf.Perf(_reg)
_store.perf = _perf
gatebridge.install(_gate, _reg)
_worker = taskworker.Worker(_store, _gate, _reg, perf=_perf)
_worker.custodian = custodian.Custodian(_reg, _gate, _store.canary, os.path.join(os.path.dirname(_gate.db_path), "models.auto.json"))
task_routes.install(app, _store, _gate, _worker, _reg, _perf)


@app.get("/health")
async def health():
    return {"ok": True, "models": len(_reg.models)}
