# Background task queue (`/api/v1`)

Clients submit work with no deadline; Intello runs it on model capacity that would otherwise go unused and reports back by callback, pull feed or polling. Design discussion: issue #1.

**Trust model.** LAN only, trusting by default. Identify yourself with `X-Intello-Client: <name>` (auto-registered). `INTELLO_TASK_AUTH=key` requires `Authorization: Bearer ik_…` (issue keys with `POST /api/v1/admin/clients`). Do not expose the port beyond the LAN.

## Endpoints
| | |
|---|---|
| `POST /tasks` | submit (`202`; `200` same idempotent task; `409` key conflict; `413` input too large; `422` invalid / `no_capable_model` / unsafe URL) |
| `POST /tasks/batch` | `{"tasks": [...]}`, up to 500 |
| `GET /tasks/{id}` · `GET /tasks?status=&kind=&since=` | status and result; bulk list |
| `GET /tasks/events?since=<cursor>&wait=30` | pull feed, long-poll, 14-day retention |
| `PATCH /tasks/{id}` · `DELETE /tasks/{id}` | change `priority`/`not_before`/`expires_at`; cancel (`409` if running) |
| `POST /tasks/{id}/ack` · `POST /tasks/ack` | result stored; Intello drops the result text |
| `POST /tasks/{id}/feedback` | `{"score": 0..1}`; below 0.5 counts as a failure in the performance ledger |
| `GET /tasks/{id}/explain` · `GET /tasks/stats` | why it is waiting; queue depth, 24 h outcomes, slots used / idle samples per model |
| `GET /quota` | per model and rule: limit, used, remaining, `source` (`header`/`counted`), next refill/reset, interactive reserve |
| `GET /models` · `GET /models/performance[?model=]` | registry; learned context ceiling and success/latency per input-size band |
| `GET /me` | your client id and callback secret |

## Task
```json
{"kind": "summarize_chapter", "key": "book-4821/ch-07", "prompt": "Summarize in 120 words as JSON.",
 "input": {"text": "…"}, "needs": ["text"], "min_tier": "medium", "priority": 40, "mode": "idle",
 "not_before": "2026-12-25T00:00:00Z", "expires_at": "2026-12-31T00:00:00Z", "max_attempts": 4, "max_cost_usd": 0,
 "output": {"format": "json", "schema": {"type": "object", "required": ["summary"]}, "max_tokens": 1024},
 "callback": {"url": "http://nas.lan:8080/hooks/intello", "events": ["done", "failed"]}, "metadata": {"book_id": 4821}}
```
`input.ref` (a URL) replaces `input.text` for large payloads. `mode`: `idle` (spare capacity only) or `normal` (any eligible slot, outside the interactive reserve). `max_cost_usd: 0` means free models only.

## Result object (poll, feed and callback)
`task_id, kind, key, status (queued|running|done|failed|expired|cancelled), result ({"text"}|{"json"}), model_used, usage, attempts, queued_at, started_at, finished_at, error ({code, message, retryable}), metadata`. Feed and callback bodies add `event` and `attempt`; results over 64 KB carry `result_url` instead.

## Callback
`POST` with `X-Intello-Event`, `X-Intello-Delivery` (`<id>:<try>`), `X-Intello-Timestamp`, `X-Intello-Signature: sha256=<hex>` where the signature is `HMAC-SHA256(secret, timestamp + "." + raw_body)`. Reject timestamps older than 5 minutes; de-duplicate on `task_id` + `attempt`. Non-2xx or a 10 s timeout retries after 30 s, 2 min, 10 min, 1 h, 6 h, then gives up (`callback_failed`).

## Matching
Eligible: `needs ⊆ features`, `tier ≥ min_tier`, context fits the model (and its learned ceiling, see below), cost rule, quota. Highest effective priority first (age adds up to +60, a client's recent share subtracts); ties go to the task for which this model is the lowest tier that qualifies. One call in flight per account.

## Quota rules (`config/models.json`)
`{"unit": "requests|tokens", "amount": N, "per": "minute|hour|day|month", "mode": "rolling|fixed|interval", "reset": {"at": "00:00", "tz": "UTC"}, "every_s": 1000}`. See `docs/MODELS.md`. Limits in the registry are declared; provider headers override them.

## Operations
`INTELLO_TASKS=0` disables the queue. `INTELLO_MODELS` points to another registry file. `INTELLO_PROBE_HOURS` (default 6, 0 = off) is the per-account header probe. `python -m intello.discover` re-lists provider models. `INTELLO_CALLBACK_POLICY=strict` blocks private callback targets (allow-list `INTELLO_CALLBACK_ALLOW`). Data: `/data/{tasks,quota,perf}.db`.

## Any API behind the same gate (upstream tasks)
Intello can throttle plain HTTP APIs the same way it throttles models, so every free tier is used from one place. Declare an upstream in `config/models.json` (`upstreams`: base URL, allowed `path_prefix`, how the key is attached, quota rules, e.g. Google Books: 1000/day resetting at Pacific midnight plus 100/min) and submit:
```json
{"upstream": "google-books", "kind": "isbn-lookup", "key": "isbn:9780141036144", "mode": "idle",
 "request": {"method": "GET", "path": "/books/v1/volumes", "query": {"q": "isbn:9780141036144"}}}
```
The result is `{"http": {"status": 200, "json": {...}}}` (or `"text"`). Clients never see the API key and cannot choose the host or leave `path_prefix` (no `..`, `//`, `@`, `?`). A `429`, or a `403` that mentions quota, holds the upstream until `retry-after` (1 h for a quota 403) and costs no attempt; `5xx` and network errors are attempts; other `4xx` (e.g. `404`) are returned as the answer. All three modes apply: `idle` spreads calls so the daily budget lasts, `normal` goes as soon as there is room, `interactive` may use the reserve. Upstreams appear in `GET /models` with `"kind": "http"` and in `GET /quota`.

## Back-off and cooldown
See `intello/pacer.py` and the section in `docs/LINTELLO_API.md`: failures cool a model down, then it restarts at half of a safe ceiling set at 85 % of the rate that failed, speeds up ~5 % per success, and forgets after sustained clean running. `pacing` is reported by `GET /quota`.

## Deployment (central LAN service)
`Dockerfile.tasks` builds a lean image (no OCR/NLP stack) that serves `intello.taskapp`; `docker-compose.tasks.yml` runs it as `intello`, bound to one LAN address and joined to `brainycat_default` so other containers reach it as `http://intello:8000`.
```
INTELLO_BIND=<lan-ip> GROQ_API_KEY=… docker compose -f docker-compose.tasks.yml up -d --build
```
Provider keys are passed through from the environment, never stored in the repo. State lives in the `intello-data` volume (`tasks.db`, `quota.db`, `perf.db`) and survives restarts, including the last provider header readings. A provider answering 401/402/403 (bad key or no credit) is parked for an hour; check `GET /api/v1/quota` for `held_until`.
