"""Lean entrypoint: only the background task queue (no OCR, NLP or writing tools).

    uvicorn intello.taskapp:app --host 0.0.0.0 --port 8100

Meant for running Intello as a small central LAN service. Trusts the LAN by default
(see docs/TASKS.md). Data goes to /data, or to INTELLO_DATA_DIR.
"""
import asyncio
import os
import signal

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

_data = os.environ.get("INTELLO_DATA_DIR")
if _data:
    for var, name in (("TASKS_DB", "tasks.db"), ("QUOTA_DB", "quota.db"), ("PERF_DB", "perf.db")):
        os.environ.setdefault(var, os.path.join(_data, name))

from intello import custodian, exam, gatebridge, judge, perf, quota, registry, steward, tasks, taskworker  # noqa: E402  (after the env defaults)
from intello.routes import task_routes  # noqa: E402

app = FastAPI(title="Intello task queue")
_reg = registry.load()
_gate = quota.Gate(_reg)
_store = tasks.TaskStore(_reg, _gate)
_perf = perf.Perf(_reg)
_store.perf = _perf
gatebridge.install(_gate, _reg)
_worker = taskworker.Worker(_store, _gate, _reg, perf=_perf)
_worker.judge = judge.Judge(_store, _perf)
_worker.custodian = custodian.Custodian(_reg, _gate, _store.canary, os.path.join(os.path.dirname(_gate.db_path), "models.auto.json"))
_worker.custodian.steward = steward.Steward(_worker.custodian, _store, _perf)
_worker.custodian.examiner = exam.Examiner(_worker.custodian, _store)
task_routes.install(app, _store, _gate, _worker, _reg, _perf)


@app.on_event("startup")
async def _pause_on_usr1():
    asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, _worker.pause)     # sent before a deploy


@app.get("/health")
async def health():
    problem = _worker.problem()         # 503: Docker shows the container as unhealthy
    return JSONResponse({"ok": not problem, "problem": problem, "models": len(_reg.models)}, 503 if problem else 200)


@app.get("/", include_in_schema=False)
async def page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "overview.html"), headers={"Cache-Control": "no-cache"})
