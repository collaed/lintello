# Lintello client guide

Lintello is a central, LAN-only service that makes the best use of free-tier allotments (LLM providers and plain HTTP APIs such as Google Books). Your project submits work that has no deadline; Lintello runs it on whichever model or API has capacity that would otherwise go unused, throttles every call against a shared budget, and tells you when it is done. Interactive calls keep a reserve that background work never touches.

Short reference: `docs/TASKS.md` · model inventory: `docs/MODELS.md` · design discussion: issue #1.
Interactive OpenAPI docs are served by the service itself: `/docs` and `/openapi.json`.

## 1. Where it runs

| | |
|---|---|
| LAN address | `http://192.168.3.27:8100` (host `fides`, bound to the LAN address only) |
| From other containers | `http://intello:8000` (container `intello` is on the `brainycat_default` network) |
| API root | `/api/v1` |
| Overview page | `http://192.168.3.27:8100/` in a browser: calls per provider and hour, free allowance used, projects, models, and what needs a person |
| Trust | LAN-trusting: no key needed. Send `X-Intello-Client: <your-project>`; it is registered on first use. Never expose the port beyond the LAN. |
| Optional keys | `INTELLO_TASK_AUTH=key` on the service requires `Authorization: Bearer ik_…` (create with `POST /api/v1/admin/clients`). A key that is sent is always checked. |

The deployed service is the **lean task queue** (`Dockerfile.tasks`): it serves the overview page at `/`, `/api/v1`, `/health`, `/docs`. The older Intello endpoints (`/v1/chat/completions`, OCR, speech, literary tools) are part of the full application and are **not** in this deployment.

## 2. Five-minute start

```bash
B=http://192.168.3.27:8100/api/v1; H='-H X-Intello-Client:my-project -H Content-Type:application/json'
curl -s $H $B/ping                                              # is it up, who am I
curl -s $H -X POST $B/tasks/validate -d '{"prompt":"Summarize.","input":{"text":"..."}}'   # dry run
curl -s $H -X POST $B/tasks -d '{"kind":"summary","key":"book-1/ch-1","prompt":"Summarize in one line.","input":{"text":"Call me Ishmael."}}'
curl -s $H $B/tasks/<task_id>                                   # poll (or use the pull feed / a callback)
python3 tools/lintello_smoke.py http://192.168.3.27:8100 --client my-project   # full self-test, 15 checks
```

## 3. Concepts

**Priority tiers** (`mode` on the task):

| mode | served | budget it may use |
|---|---|---|
| `interactive` | first in line | everything, including the interactive reserve |
| `normal` | as soon as a capable model has a slot | everything above the reserve (16 %; for a limit with a fixed reset it shrinks to 0 towards the reset, because what is left then is lost; in a rolling window at most 40 requests a day, 8 an hour or 2 a minute) |
| `idle` (default) | only on capacity that would otherwise be lost | above the fill threshold: the reserve and 8 % more, plus 40 % of what `interactive` and `normal` calls used over the last day, at most 48 % (falling to 0 as a fixed window nears its reset) |

An `idle` task in the last 10 % of its lifetime (`expires_at`) is treated as `normal`, so it is not dropped for lack of slack. A `normal` task that has waited 10 minutes may dip into the reserve once per 10 minutes per model, so it still progresses under sustained interactive load.

**Which work deserves `normal`?** The few tasks that matter more than the bulk, such as a summary made from many summaries. Give them their own `kind` and send them as `normal`; leave the bulk `idle`. Late in the day the bulk has used the good models down to the level where `idle` waits, and an `idle` task then takes whatever is free. Measured on 26 December 2026 with combined notes for books (about 50 an hour next to more than 1,000 plain summaries; different books in each group): `idle` scored 0.70 on average with 15 of 67 calls cut off, `normal` 0.94 with 0 of 59 cut off. If everything is `normal`, nothing goes first.

**Latency awareness:** for `interactive` tasks, from the ledger, if a model's recent p50 (the latest 20 successful runs, none older than 6 h, at least 5) is more than 3x and 2 s slower than another model that can take the task right now, the slow one steps aside for up to 20 s. For `normal` tasks the same holds only when the gain is 30 s or more and the faster model is about as good at this kind of task. `idle` tasks keep the cheapest-sufficient-model order. Recent latency is visible in `GET /models/performance` as `recent_latency`. A new task and a freed slot are looked at immediately (at most five passes a second), so an interactive call normally starts within half a second.

**Matching.** A task declares `needs` (features such as `vision`, `json`, `reasoning`, `tools`), `min_tier` (`lite` < `medium` < `large`) and its size (`context_tokens`). Lintello only uses a model that has all the features, a high enough tier, a context window (and learned ceiling) that fits, and a quota slot. Among equal-priority tasks, a model takes the one for which it is the *lowest* qualifying tier, so large models are not spent on work a small one can do. `max_cost_usd: 0` (default) means free models only.

**Quota strategies.** Free allotments differ: 100 requests/day, one request per N seconds, tokens per minute, different reset times. Each limit is a rule (`rolling`, `fixed` with a timezone reset, or `interval`), per model and per account. Requests per minute are counted when a call starts, also when it is refused or never answered; tokens and longer windows when the answer comes. Provider rate-limit headers override the local count when they are lower. See `GET /quota` and `docs/MODELS.md`. Limits in the registry are *declared*; Groq's have been confirmed against its headers. Cloudflare says that its free 10,000 neurons a day start again at 00:00 UTC, but it seems to count the last 24 hours; when it says they are used up, Lintello asks again every half hour. Two names that the provider counts together share one count (`quota_of` in the registry): Google answers `gemini-2.5-flash` from the daily calls of `gemini-3.5-flash-lite`.

**Back-off and cooldown (adaptive pacing).** When a service pushes back (429, 5xx, timeout) Lintello learns from it, per model:
1. It measures the pace *we* were running just before the failure (mean spacing of our recent calls).
2. It **cools down**: at least the provider's `retry-after`, otherwise 30 s, 60 s, 120 s … (cap 1 h, +≤10 % jitter), doubling on repeated failure. When a 429 was not caused by our pace (see below), only refusals in a row double it: one good answer in between brings it back to 30 s. Such refusals also do not lengthen the pause after another kind of failure. A `retry-after` that proves wrong (the next call is refused too) no longer counts alone: the wait is then also at least 30 s, 60 s, 120 s … until a call succeeds. The cooldown blocks every mode.
3. It sets a **safe ceiling at 85 % of the failing rate** and restarts at **half of that** (slow start): the first call after the cooldown is a probe, then calls are spaced out (from the start of one to the start of the next), and each success speeds up by about 5 % until the ceiling is reached, never beyond it.
4. If it fails again at the ceiling, the ceiling drops again and the cooldown doubles.
5. After 15 minutes at the ceiling without a refusal caused by our pace (a passing server error does not count) it relaxes the ceiling by 10 %; once that would exceed the rate that originally failed, the memory is cleared (the trouble was transient). Five successes in a row also take one failure off the counter.
One call that gets no answer at all (a timeout) or a bad gateway error (502) changes nothing if the call before and the call after it succeed; two in a row start the steps above. After a pause for such hung calls one call goes first, and `normal` and `idle` work waits for its answer (at most 2 minutes): otherwise every free slot would start a call that hangs again. A lone failure with no sign that our pace was the cause (a single recent call, e.g. an outage or an exhausted quota) only cools down; no speed limit is invented. The same holds when the provider names the wait and we made at most half of the calls its declared limit per minute allows: then somebody else is using the same key. And it holds when at least twice as many calls were answered in some minute of the last 6 hours: then the service is busy, not our pace too fast. The same goes for a refusal of one model while the calls of all models together are clearly below the limit per minute of the account. Interactive calls ignore the recovery spacing (they may test the water) but not the cooldown. A server error (5xx) or timeout of a *model* also only cools down: measured over 1,700 calls, they come just as often when Lintello calls slowly, so they say nothing about the pace. The same goes for a plain HTTP API whose provider states a rate per minute. For other HTTP APIs, where the pace is our guess, they still teach a slower one. State is persisted. Inspect it in `GET /quota` and `GET /models` as `pacing`: `{"state": "normal|cooling|recovering", "failures", "cooldown_until", "current_interval_s", "safe_interval_s", "failed_at_interval_s", "reason"}`.

**Performance ledger.** Every run is recorded with its real input size, latency and outcome. Lintello learns each model's usable context ceiling (e.g. "fine up to 79k of its declared 120k") and prefers other models above it. Send quality scores (section 8) to teach it about real results, per task `kind`.

## 4. Endpoints

All paths are under `/api/v1`. Send `X-Intello-Client` on every call.

| Method and path | Purpose |
|---|---|
| `GET /ping` | liveness, your client id, auth mode. `ok: false` with a `problem` when tasks are accepted but no longer started; they stay queued and run once it is fixed |
| `POST /tasks/validate` | dry run: normalised task, capable models, who could run it now. Nothing is stored |
| `POST /tasks/test-callback` | send one signed sample delivery to `{"url": …}` to test your receiver |
| `POST /tasks` | submit (`202` new, `200` same idempotent task) |
| `POST /tasks/batch` | `{"tasks": [...]}`, up to 500; one result per task |
| `GET /tasks/{id}` | status and result |
| `GET /tasks?status=&kind=&since=&limit=` | list yours (no results; reconcile after downtime) |
| `GET /answers?kind=&key=&below=&since=&before=&limit=` | who answered what, without the text: `task_id`, `kind`, `key`, `model`, `score`, `at`, newest first. Acknowledged and replaced tasks are included, so you can find a wrong score and send a new one. `below=0.5` lists only your poor scores; without `since` it covers the last 24 hours; pass `next` as `before` for the next page |
| `GET /tasks/events?since=<cursor>&wait=30&limit=100` | pull feed (long poll); `limit` up to 500. `since=latest` returns only the cursor of the newest event, at once: start there if you keep no cursor, before you send your first task. `since=0` replays 14 days, which can be more than 100,000 events |
| `PATCH /tasks/{id}` | change `priority`, `mode`, `not_before`, `expires_at` while queued |
| `DELETE /tasks/{id}` | cancel a queued task (`409` if running) |
| `POST /tasks/{id}/ack` · `POST /tasks/ack` | "result stored": Lintello deletes the result text (a marked answer stays readable next to its mark for 7 days, section 8) |
| `POST /tasks/{id}/feedback` | `{"score": 0..1}` quality signal |
| `GET /tasks/{id}/explain` | why a task is still waiting: `reasons` in words, and `blocking` as data per candidate (`unit`: requests, tokens or credits, `per`, `limit`, `left`, `needed`, `kept_free`, `refills`), so you can size a call to fit. A task queued for a minute also says it in one line in its own view (`GET /tasks/{id}`, field `waiting`; up to 10 seconds old). To follow many tasks, read `GET /tasks/events` and not each task. `earliest_start` is the soonest moment a model could take it; other tasks may still go first. `runs` lists every call made for the task, in any status: `model`, `outcome` (`ok`, `truncated`, `empty`, `invalid_output`, `timeout`, `server`, `overflow`), tokens, seconds, score, and `detail`: what was wrong with an answer that was not used. A failed task has `runs` in its own view too |
| `GET /tasks/stats` | your queue depth, 24 h outcomes, per-model slots used and idle samples |
| `GET /models` | every model/API with declared and learned capabilities, key availability and live quota |
| `GET /models/judged[?kind=&model=&limit=]` | the judge's marks of your own answers with its reasons (section 8) |
| `GET /models/performance[?model=]` | success and latency by input-size band, learned ceiling; per kind: quality, p50/p95 latency, answer size |
| `GET /overview` | the figures behind the overview page, for all clients together, read at most every 30 s: `accounts` (calls per hour, `allowance`, how many models are ready), `models`, `clients`, `failures`, `unused` free providers (those worth a key first, those tried last, from `config/leads.json`). An account whose allowance a person must claim each day has `claim` with `due`. No prompt, answer or key. A limit per minute or hour is shown as what it allows in a day |
| `GET /quota` | per model and rule: limit, used, remaining, `source` (`header`/`counted`), next refill/reset |
| `GET /me` | your client id, limits, and the secret used to sign your callbacks |
| `PUT /me/limits` | your own ceiling for background work: `{"idle_per_day": 2000}` (`null` = none) |

## 5. Submitting a task

```json
{
  "kind": "summarize_chapter",
  "key": "book-4821/ch-07",
  "prompt": "Summarize the chapter in 120 words. Return JSON {\"summary\": str}.",
  "input": {"text": "…chapter text…"},
  "needs": ["text"], "min_tier": "medium", "context_tokens": 6400,
  "priority": 40, "mode": "idle",
  "not_before": "2026-12-25T00:00:00Z", "expires_at": "2026-12-31T00:00:00Z",
  "max_attempts": 4, "max_cost_usd": 0,
  "output": {"format": "json", "schema": {"type": "object", "required": ["summary"]}, "max_tokens": 1024},
  "callback": {"url": "http://brainycat:8000/hooks/lintello", "events": ["done", "failed"]},
  "metadata": {"book_id": 4821}
}
```

| Field | Meaning |
|---|---|
| `prompt` (required) | the instruction |
| `kind` | label for statistics and per-kind quality (default `task`) |
| `key` | idempotency key, unique per `(client, kind, key)`. Same payload → `200` and the same `task_id`; different payload → `409` unless `replace: true`. If you scored the replaced answer below 0.5, the replacement goes to another model. Everything that shapes the answer is part of the payload (policy, group, system, temperature...), so build the key from all of it |
| `input.text` / `input.ref` | inline text (max 200 000 chars, else `413`) or an `http(s)` URL fetched when the task is picked |
| `input.images` | up to 4 images for models that can see, each a data URL: `data:image/jpeg;base64,…` (or `png`, `webp`; no line breaks; at most 2,000,000 characters, about 1.5 MB, else `413`). `vision` is added to `needs` by itself, and `context_tokens` counts 1,500 per image. The images are deleted when the task ends. Not together with `judge` or `upstream`. |
| `needs`, `min_tier` | capability filter (default `["text"]`, `lite`). `output.format: "json"` adds `json` for you |
| `context_tokens` | estimated input + output; default `len(prompt+input)/3 + output.max_tokens` |
| `priority` | 0–100, compared within a mode; waiting adds 2 per hour (at most 60), a client's share of the last hour's calls subtracts up to 150 (see *Sharing between clients*) |
| `mode` | `interactive`, `normal`, `idle` (section 3) |
| `not_before`, `expires_at` | ISO-8601 UTC. An expired task becomes `expired` and fires its callback |
| `max_attempts` | 1–10 (default 3). A 429 does not count as an attempt |
| `output` | `{format: text|json, schema?, max_tokens}`. With a schema Lintello validates and retries once with a stricter instruction. `complete: true`: a text cut off at `max_tokens` is not an answer (see below) |
| `callback` | `{url, events}`; events from `queued running done failed expired cancelled`, default the four final ones |
| `metadata` | opaque JSON returned unchanged everywhere |
| `system`, `temperature` | optional system instruction (kept apart from the prompt, appended to Lintello's own) and sampling temperature 0–2. Both are part of the idempotency hash |
| `providers`, `exclude_providers`, `models`, `exclude_models`, `data` | where the text may go (section 5a) |
| `group`, `affinity`, `affinity_wait_s` | keep the tasks of one job on one model (section 5b) |
| `cache` | `true` or `"keep"`: reuse your own earlier answer to the same request (section 5c); default off for model tasks |
| `judge` | `{sample, criteria?}`: have a random share of the answers marked by a strong model (section 8). Not part of the idempotency hash |
| `min_quality` | 0–1; skips models whose recorded score for this `kind` is clearly lower, once they have 5 scored runs (section 5b) |

**Cut-off texts.** When a model stops at `max_tokens`, the text ends mid-sentence. The task is still `done`, with `usage.truncated: true` (in the task, the event feed and the callback): check it before you publish. With `output.complete: true` a text gets 2000 tokens more than `max_tokens` from the start (`max_tokens` is then the length you aim for, so say the length in the prompt too); if it is still cut off, the same model is asked once more, with another 2000 tokens and told to stay within 0.7 × `max_tokens` words (so an answer can be longer than you aimed for, but it is complete); if that is cut off too, it uses an attempt and another model tries. Where a provider's token limit leaves no space for this, the first call uses `max_tokens` and only the second one gets more. Without it, models that finish within your limit are preferred for the next tasks of that `kind`. JSON answers always get the extra room like this, because a cut-off JSON is never usable. A cut-off answer is never cached.

A field Lintello does not know (a typo, or a newer field) does not fail the task: the submit answer and `/tasks/validate` list it under `ignored_fields`. `PATCH` refuses fields it cannot change.

Resubmitting after an ack: an acked task keeps its `key`, so a client that wants the result again sends the same payload with `replace: true` (a `200` returns the stored result only if it is still within retention).

`json` is available on every text model because Lintello enforces it itself (validate, retry once), not because every provider has a JSON mode. Where a model has one, Lintello uses it when your `schema` says `"type": "object"`, or, without a schema, once five answers in a row for the same `kind` were objects. It prevents broken quotes, so fewer answers have to be asked again, but it can only return an object: state `"type": "array"` in the schema if you want a list.

**Result object** (poll, feed and callback share it):

```json
{"task_id": "tsk_1b0245db045c40d48bde", "kind": "example", "key": "ex-1", "status": "done",
 "result": {"json": {"colours": ["red", "blue"]}}, "model_used": "gemini-3.1-flash-lite",
 "usage": {"input_tokens": 76, "output_tokens": 9}, "attempts": 1,
 "queued_at": "2026-12-24T17:33:59Z", "started_at": "2026-12-24T17:34:00Z", "finished_at": "2026-12-24T17:34:01Z",
 "error": null, "metadata": {"book_id": 42}, "priority": 50, "mode": "normal",
 "not_before": null, "expires_at": null, "acked": false}
```

`status`: `queued`, `running`, `done`, `failed`, `expired`, `cancelled`. `result` is `{"text": …}`, `{"json": …}` or `{"http": …}`. On failure `error` is `{"code", "message", "retryable"}` with `code` one of `context_overflow`, `provider_error`, `invalid_output`, `request_too_large`, `content_refused`, `no_capable_model`, `pinned_model_unavailable`, `expired`. Results over 64 KB are not inlined in feed/callback bodies: they carry `result_url` instead (fetch it with the same client header).

**Failure behaviour.** 429 or `retry-after` from a provider: only that model is held back until the stated time and the task goes back to the queue (no attempt used). If the refusal names the daily limit (Google does), Lintello uses that number instead of the declared one for a week and waits for the stated reset, without slowing down afterwards. If it names a limit shared by all models of the account (OpenRouter's free models), the whole account waits for the stated reset. 401/402/403 (bad key, no credit): the whole account is parked for an hour. A 403 about the text itself (a content rule of the provider): another model at once, no attempt used; if none is left, `failed` with `content_refused`. 503/529 (the provider is overloaded): only that model cools down; a `normal` or `idle` task goes back to the queue with no attempt used. A call that has most likely hung is given up early: after ten times the model's recent p90 latency (at least 30 s, and always enough for a full `max_tokens` answer at its usual speed), instead of 120 s or more; the call after such a failure gets the full time again. For an `interactive` task it is a third of that (at least 10 s), because a second call then usually answers sooner than a slow first one. Another 5xx or a network error (and a 503 for an `interactive` task): one attempt, exponential back-off per task. The first call of a task that gets no answer (a timeout) is made again at once, on another model if one can take the task (measured: on the same model 13 % of the second calls hung too, on another one 1 %). A task with an `affinity` stays with its group's model. Context overflow: re-matched to a larger window, else `failed`. One call over a provider's per-minute token limit (`413`, or a 429 that says "request too large"): another model at once, no attempt used; if none is left, `failed` with `request_too_large` (split the input, or lower `output.max_tokens` if the message names output tokens). **If you want an object, say so in the schema** (`"schema": {"type": "object", "required": [...]}`): models that can force valid JSON then do so from the first call; without a schema only on the retry. JSON inside a code fence or after an introductory sentence is accepted when it is most of the answer. Invalid JSON/schema (the error quotes how the answer starts): one immediate stricter retry, then an attempt, on another model when there is one. Empty answer: usually a model that spent `max_tokens` on reasoning (models that accept a limit on that get one, so this is rare), so it is asked again with 2000 tokens more, and Lintello remembers that for the model for a week (`output.max_tokens` is meant for the answer; `usage.output_tokens` can therefore be higher). The same goes for a text that is cut off with less than half of `max_tokens` written. Still empty: another model tries at once, no attempt used, at most twice; after two such models the task (`normal` or `idle`) goes to a model with good results for its `kind`, as long as one is due to be free within 10 minutes (`idle`: an hour) of the last failure, instead of to an unproven one; after that any free model may take it. Service restart: running tasks go back to `queued`; nothing is lost.

### 5a. Where the text may go: providers, models and data policy

Applied after capability matching, so the error says whether *nothing is big enough* or *your policy is too strict*.

| Field | Meaning |
|---|---|
| `providers` | allow-list of provider names (`groq`, `google`, `mistral`, `cohere`, `cloudflare`, `openrouter`, `nvidia`, `kilo`, `munito`, `agnes`, `zai`, `merkium`, `dlnew`, `opentyphoon`, `aethercomputee`, `tokenharbor`, `kado`, `requesty`, `freeinference`, `vaaya`, `uncensoredlabs`, `malibu`) |
| `exclude_providers` | deny-list |
| `models` | exact model names from `GET /models` (their order is also the start order for a group, 5b) |
| `exclude_models` | model names to leave out. For a **second opinion** send the same task under a new `key` (e.g. `<key>/2`) with `exclude_models: ["<model_used of the first answer>"]`: no score, no `replace` and no change to the prompt needed, and the first answer stays |
| `data` | `"any"` (default) or `"no_training"`: only providers declared `trains_on_inputs: false`. **Fails closed**: `unknown` is not admitted. |

*Per-client default*: `PUT /api/v1/admin/clients/{client_id}/policy` with the same fields (also accepted as `policy` on `POST /admin/clients`), shown by `GET /me`. A task may **narrow** it (intersection of allow-lists, union of deny-lists, `no_training` cannot be lifted) and never widen it. Unknown provider or model names are a `422`, so a typo cannot silently starve a task.

*Declared, not verified.* `config/models.json` carries a `data_policy` per provider. Today: `groq`, `dlnew`, `kado` and `vaaya` declare `false`, `google` (unpaid quota), `kilo`, `agnes`, `opentyphoon`, `tokenharbor`, `requesty` and `freeinference` declare `true`, the others `unknown`, so `data: "no_training"` currently means those four. The operator should check these against the current terms and edit them. The operator of the installation in section 12 has accepted that providers may train on what is sent, so `any` stays its default and no client policy is set. `GET /capacity?data=no_training` shows what the stricter choice would cost.

If the filters remove every capable model: `422 no_capable_model` with `failed_constraint` (`providers`, `models` or `data`), `reason` (`provider_not_allowed`, `model_not_allowed`, `data_policy`), `closest_model`, the effective `filters` and the `removed` list. `POST /tasks/validate` returns `removed_by_filters`, and `GET /tasks/{id}/explain` returns `removed` (with reasons such as `excluded_for_task`, `min_quality`, `affinity_pin`) next to `candidates`. `GET /tasks/stats` counts the removals for queued work (`candidates_removed_for_queued_tasks`) and rejected submits per day (`rejected_submits_by_day`). Upstream (HTTP) tasks are exempt: they name their upstream explicitly.

### 5b. One job, one model: groups, affinity and `min_quality`

Tasks that share a `(client, group)` can be kept on one model. `affinity`:

* `none` (default): `group` is only a label (`GET /tasks?group=...`).
* `prefer`: the first task of the group that is claimed **pins** the group to the model serving it (a model that is not yet proven for this `kind`, or whose `fitness` is at least 0.2 lower than another's, does not pin while the better one can take tasks within the hour; nor does a model with fewer than 20 calls left in the next hour while a similarly good one has more: `pinned_model` and `affinity_met` are then `null`). Later tasks wait up to `affinity_wait_s` (default 1800) for that model, then run on any capable model. The wait is skipped when it cannot succeed: the pinned model is gone or parked, or has no free slot before the wait would end. The task reports `affinity_met: false` when it ran elsewhere. If the pinned model has not delivered any task of the group yet, or its score fell below the task's `min_quality`, the pin moves to the model that did; the task view (`pinned_model_moved`) and `GET /groups/{group}` (`moved`) then say `from` which model, `at` what time and the `reason`.
* `require`: only the pinned model may serve the task, however long it takes (bounded by `expires_at`). If the pinned model becomes unavailable (removed, no key, blocked by a canary, or parked as `model_gone`, `no_quota` or `auth`) the task fails with `error.code: "pinned_model_unavailable"`, and a `422` at submit says so if the pinned model cannot serve the task at all.

A group can **start on a chosen model** without a first task: send `models: [...]` with `affinity` (the first listed model that can serve the task becomes the pin), or `PUT /groups/{group}` with `{"model": "name"}`. `GET /groups/{group}` shows the pin, whether it is available, task counts and `models_used`; `DELETE /groups/{group}` forgets the pin, so a client restarts a group deliberately.

`min_quality` uses the ledger: per `(model, kind)` the mean of the latest 100 `POST /tasks/{id}/feedback` scores. A model with fewer than 5 scored runs for that kind is admitted, so it can learn. After that it is skipped when its mean is **clearly** below your value: lower by more than the standard error of its scores. So one weak answer among five does not drop a good model, and with more scores the margin shrinks to almost nothing. `GET /models/performance?kind=summary` returns `quality: {avg_score, samples, runs, enough_for_min_quality}` per model, so "0.9 from 40 runs" is distinguishable from "0.9 from 2". Each model's `by_kind` also has `p50_latency_s`, `p95_latency_s`, `empty` (runs without an answer) and `p50_answer_chars`. Compare that last one between models: if your score only measures whether what a model proposed is *correct*, a model that proposes little scores as well as one that does the whole job, and the answer size shows the difference. The score depends on your inputs too: a harder document lowers it for every model.

**Quality also decides who goes first**, without any setting. Per `(model, kind)` the ledger gives a `fitness`: the share of usable answers times the mean feedback score, both over its latest 100 runs, so a check you add or tighten shows within hours. For a task, the share is taken mostly from runs with an input of about the same size, so a model that is good on short inputs and fails on long ones gets the short ones. A model that gave nothing but timeouts (three or more) for a kind in the last 24 hours goes last for that kind. A model steps aside when another model that is free right now is at least 0.1 better for that kind, or 0.1 more for every tier it is larger, so scarce large models must earn their use. It leaves a better model on another account one task at a time, not the whole queue. Models that see images and have a daily limit are kept for images: while image tasks wait for such a model, an `idle` text task leaves it to them for up to 3 minutes, whatever its `priority`, if another model can take the text within a minute. It never blocks: if the better model is busy or out of quota, the other one runs (for up to 3 minutes a task is left for a good model that is only busy: a `normal` task if the free model has a record for the kind and its fitness is at least 0.2 lower, an `idle` one only if it is below 0.5). A model with fewer than 5 runs is tried by one task in five while a proven model is free, and by any task otherwise (unless it never gave a usable answer to any kind of task: then untested models go first), and one with runs but fewer than 5 scores counts at the kind's average score. `GET /tasks/{id}/explain` shows each candidate's `fitness`. Sending feedback is what makes this work.

### 5c. Not paying twice: `cache` for model tasks

With `"cache": true` a finished answer is kept for your client only, and the same request is then `done` in the submit response itself, with `usage.cached: true`, `cached_at` and the original `model_used`: no call, no quota. "Same request" means everything that shapes the answer: `kind`, `prompt`, `input.text`, `system`, `temperature`, `output`, `needs`, `min_tier`, `context_tokens`, `max_cost_usd`, `min_quality` and the effective filters (not `key`, `priority`, `mode` or `group`).

* `true`: kept at most 24 hours, and dropped when you **ack** the task, like the result itself.
* `"keep"`: kept 24 hours even after the ack. Use it if you ack at once and still expect to regenerate.
* `false` or absent: neither read nor written.
* Feedback below 0.5 drops the answer in both modes, so a bad answer is not served again.
* Only a hash of the request is stored next to the answer, never the text. `input.ref` cannot be cached (`422`): what is behind the URL can change.
* `affinity: "require"` still holds: a cached answer from a model other than the group's pin is not used, and a hit pins a group that has no model yet.

## 6. Being told it is done

Use any combination; all return the same object.

**Poll:** `GET /tasks/{id}`; after downtime reconcile with `GET /tasks?status=done&since=<iso>`.

**Pull feed** (recommended for apps that restart or sit behind NAT). Keep the cursor in your database:

```python
import json, urllib.request
BASE, H = "http://192.168.3.27:8100/api/v1", {"X-Intello-Client": "my-project"}
cursor = load_cursor() or "0"
while True:
    req = urllib.request.Request(f"{BASE}/tasks/events?since={cursor}&wait=30&limit=100", headers=H)
    out = json.load(urllib.request.urlopen(req, timeout=40))
    for ev in out["events"]:
        if ev["event"] == "task.done":
            store_result(ev["task_id"], ev["result"], ev["metadata"])
            post(f"{BASE}/tasks/{ev['task_id']}/ack")           # lets Lintello drop the result text
    cursor = out["cursor"]; save_cursor(cursor)                 # after storing, so each event is seen exactly once
```
Events are kept 14 days. A cursor is an opaque integer string; pass back the last one you stored.

**Callback** (push). `POST` to your URL with the result object plus `event` (`task.done`…) and `attempt`, and these headers:

| Header | Value |
|---|---|
| `X-Intello-Event` | `task.done`, `task.failed`, … |
| `X-Intello-Delivery` | `<delivery-id>:<try>`, unique per try |
| `X-Intello-Timestamp` | unix seconds; reject if older than 5 minutes |
| `X-Intello-Signature` | `sha256=` + hex `HMAC-SHA256(callback_secret, timestamp + "." + raw_body)` |

Get your `callback_secret` from `GET /me`. Verify on the **raw** body:

```python
import hmac, hashlib, time
def verify(secret: str, headers, raw_body: bytes) -> bool:
    ts = headers["X-Intello-Timestamp"]
    if abs(time.time() - int(ts)) > 300:
        return False
    want = hmac.new(secret.encode(), ts.encode() + b"." + raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(headers["X-Intello-Signature"], f"sha256={want}")
```
```js
// Node: const crypto = require("crypto")
const ok = (secret, h, raw) => Math.abs(Date.now()/1000 - +h["x-intello-timestamp"]) < 300 &&
  crypto.timingSafeEqual(Buffer.from(h["x-intello-signature"]),
    Buffer.from("sha256=" + crypto.createHmac("sha256", secret).update(h["x-intello-timestamp"] + "." + raw).digest("hex")));
```
Delivery is at-least-once, 10 s timeout, retried after 30 s, 2 min, 10 min, 1 h, 6 h, then given up (the result stays available by poll and feed). De-duplicate on `task_id` + `attempt`. Callback URLs may be LAN addresses; link-local, multicast and reserved addresses are refused (checked at submit and again at delivery). Test your receiver with `POST /tasks/test-callback`.

## 7. Any API behind the same throttle (upstream tasks)

Plain HTTP APIs are declared in `config/models.json` under `upstreams` (base URL, allowed `path_prefix`, methods, headers, how the key is attached, quota rules, cache time). `GET /ping` lists those that are ready under `upstreams`, and those waiting for a key (with the variable the operator must set) under `upstreams_missing_key`.

| Upstream | `path` starts with | Paced at | Cache | Notes |
|---|---|---|---|---|
| `google-books` | `/books/v1/` | 1000/day, 100/min | 7 d | key configured |
| `open-library` | `/` | 1.5 s | 7 d | search, ISBN, works, authors |
| `open-library-covers` | `/` | 1.5 s | 7 d | binary; `?default=false` gives a 404 instead of a blank image |
| `loc-sru` | `/LCDB` | 2 s | 7 d | XML |
| `loc-id` | `/` | 2 s | 7 d | append `.json` to a record path |
| `wikidata` | `/sparql` | 1 s | 1 d (GET) | long queries: `POST` with `request.form: {"query": "..."}` |
| `gutendex` | `/books` | 1.5 s | 7 d | slow; its host is sometimes unreachable |
| `itunes` | `/` | 3 s | 7 d | about 20 calls a minute |
| `viaf` | `/viaf/` | 2 s | 30 d | author authority: `/viaf/AutoSuggest?query=`, `/viaf/search?query=<CQL>`, `/viaf/<id>` (a cluster can be 1 MB) |
| `internet-archive` | `/advancedsearch.php`, `/metadata/` | 1.5 s | 7 d | search (`output=json`, `fl=identifier,title`) and item metadata, no downloads |
| `inventaire` | `/api/search`, `/api/entities` | 1.5 s | 7 d | community metadata on Wikidata ids |
| `bookbrainz` | `/1/` | 1.5 s | 7 d | `/1/search?q=&type=work` |
| `librivox` | `/api/feed/` | 2 s | 7 d | add `format=json` |
| `standard-ebooks-new` | `/feeds/atom/new-releases` | 5 s | 1 d | XML, the latest releases only |
| `standard-ebooks` | `/feeds/` | 5 s | 7 d | **needs a key** (`STANDARD_EBOOKS_BASIC`): the full OPDS catalogue is for members of their Patrons Circle |
| `hardcover` | `/v1/graphql` | 1 s | none | **needs a key** (`HARDCOVER_API_KEY`); GraphQL queries only, a `mutation` is a `422` |
| `munito-decisions` | `/inference/v1/systemone` | 200/min, about 6,400/day (measured with texts of 2,000 characters; resets 00:00 UTC) | none | decision model, about 0.2 s, but up to 30 s when Munito is overloaded (Lintello waits 90 s), see below |
| `gemini-decisions` | `/v1beta/decisions` | 30/min, 1000/day | none | decision model, a second opinion; the pace is our own guess |
| `cloudflare-embeddings` | `/embeddinggemma-2` | 60/min, 10,000/day (our own ceilings) | none | texts to vectors, see below |

```json
{"upstream": "open-library", "kind": "isbn-lookup", "key": "isbn:9780140328721", "mode": "idle",
 "request": {"method": "GET", "path": "/isbn/9780140328721.json", "query": {}}}
```

A `POST` upstream takes a body instead, e.g. `{"upstream": "hardcover", "request": {"method": "POST", "path": "/v1/graphql", "body": {"query": "{ books(limit: 1) { title } }"}}}`.

**Decision models** (`munito-decisions`, `gemini-decisions`) answer typed questions about a text with probabilities instead of prose, use no model quota and cannot answer off the format. Up to 64 questions a call, of type `noul` (yes or no), `choice` (`criteria`: an object of options) or `score` (`criteria`: an ordered array of levels):

```json
{"upstream": "munito-decisions", "kind": "title-check", "key": "title:123", "mode": "normal",
 "request": {"method": "POST", "path": "/inference/v1/systemone", "body": {
   "model": "perplexity-ai/pplx-decider-v1.3",
   "state": "Title: Moby-Dick\n\nText: Call me Ishmael. Some years ago ...",
   "questions": {"same_book": {"type": "noul", "instructions": "Does the text come from the book with this title? Answer no if it belongs to another book, even by the same author."}}}}}
```

The answer is in `result.http.json.answers.same_book.noul` (0 to 1). For `gemini-decisions` the path is `/v1beta/decisions`, the model `gemini-decision-2`, and the text goes in `input` instead of `state`. Measured on 2026-12-26 with 45 passages of 2,000 characters from the middle of a book, each with its own title and with another book's: the two models separate them equally well (0.97 of 1 for the ranking), but 0.5 is a poor cut-off, because a passage that says nothing about its title gets 0.2 to 0.5. Under about 0.02 the title was wrong each time we looked. Include the start of the text when the question is about its source: in BrainyCat's test on 27 books, the first 500 characters plus 1,500 from the middle gave right titles 0.525 or more, another book by the same author 0.437 or less (13 cases) and unrelated titles under 0.01, while 2,000 characters from the middle alone mixed the first two. Set your own cut-off on cases you know.

**Embeddings** (`cloudflare-embeddings`) turn a text into 768 numbers, so that texts about the same thing lie close together, also across languages. Use them to find duplicates, similar books, or a text that does not fit its title.

```json
{"upstream": "cloudflare-embeddings", "kind": "embed", "key": "embed:batch-17", "mode": "idle",
 "request": {"method": "POST", "path": "/embeddinggemma-2", "body": {"input": ["first text", "second text"]}}}
```

The vectors are in `result.http.json.result.data[i].embedding`, in the order of the texts. Compare them by cosine. A request may be 64 KB, about 20 texts of 2,000 characters (accented letters count up to 6 bytes each), and the answer is about 10 KB per text, so `ack` each task when you have stored it. `"dimensions": 256` in the body gives shorter vectors. Tested on 2026-12-26 with ten English and ten French descriptions of the same books in different words: the right partner came first for 9 of 10 in both directions, but the similarities lie close together (partners 0.68 or more, other books up to 0.70), so rank candidates and set a cut-off on cases you know. **To match a short text with a long one, put an instruction in front:** `task: search result | query: ` before the short text (a title, a question) and `title: none | text: ` before the long one. BrainyCat measured it on 26 December 2026 with 300 summaries, each against about 300 titles, at 768 numbers: the book's own title came first for 259 with the instructions and 230 without, and fell beyond rank 10 for 19 instead of 31. With 256 numbers and no instructions it was 226 and 40. Embed all texts you compare in the same way. It is cheap: 16,000 texts of 400 tokens use about 1,000 of Cloudflare's 10,000 free credits a day, which the chat models there share. Vectors of different models cannot be compared, so keep one model for all your texts.

**When an API is used up.** The answer to `POST /tasks` and every view of a queued upstream task have `held_until`: the time (ISO-8601) from which the API can answer again, when that is a minute or more away (the provider refused, for example for its daily limit, or one of the ceilings above is reached), otherwise `null`. The task stays queued and runs by itself then. Check it on submit to pause a long run instead of sending the rest elsewhere.

* **Request:** `method`, `path`, `query`, and for a `POST` either `body` (JSON) or `form` (form fields). You cannot choose the host or leave `path_prefix` (no `..`, `//`, `@`, `?`, `#`), and the key is never returned. An upstream that needs a key it does not have answers `422 no_capable_model` with `failed_constraint: "key"`, `reason: "missing_key"` and the variable name.
* **Result:** `{"http": {"status": 200, "json": {...}}}`, or `"text"` for XML and plain text. A **binary** answer gives `{"content_type", "bytes", "content_url"}`; fetch the bytes from `content_url` (`GET /tasks/{id}/content`, same client). Over 5 MB the task fails with `response_too_large`.
* **Redirects** are followed on the upstream's own host and on the hosts its entry allows (covers go to `archive.org`), without the credential when the host changes. Any other redirect is returned to you as the answer.
* **Cache, per client:** a `200` on a `GET` is kept for the time above. The same request by the same client is then `done` in the submit response itself, with `usage.cached: true` and `cached_at`, no call and no quota. `"cache": false` on the task forces a fresh call. Another client's identical request is a separate call: a hit would disclose what the first one asked.
* **Errors:** `429`, or a `403` mentioning quota, holds the whole upstream until `Retry-After` (no attempt used), and so does a rate-limit message in the `errors` of a GraphQL `200`; no answer within `timeout_s` of the registry entry (default 30 s, `gutendex` and `munito-decisions` 90 s) is an attempt; `529` (overloaded) pauses the upstream and the task waits, no attempt used; any other `5xx` is an attempt; other `4xx` (e.g. `404`) is the answer.
* **Pacing:** each upstream is one queue with its own slot, independent of the model accounts, so a batch of 500 lookups is one paced stream and delays no model call. `normal` and `idle` keep 16 % of the pace free for `interactive` (a 1.5 s interval runs at about 1.8 s). `GET /capacity` reports upstreams under `by_upstream`, outside the model totals.
* **Identification:** calls carry `User-Agent: Lintello/1.0 (self-hosted API queue)`. The operator can set `INTELLO_USER_AGENT` to add a contact address, which Open Library and Wikimedia ask for from heavy users.

## 8. Feeding quality back

`POST /tasks/{id}/feedback {"score": 0.0–1.0}` after your own check (spelling fidelity, identification confirmed…). A score below 0.5 counts as a failure at that input size for that model and task `kind`. `GET /models/performance?model=<name>` shows success and latency per input-size band, the learned `learned_ceiling`, and `by_kind` quality. The ceiling is soft: it only redirects a task while another capable model exists, and only the last 30 days count.

A new score replaces the old one, also after an `ack` or a `replace` (use the old task id). Example: a model answers "nothing to extract" and you doubt it. Score it 0 and submit again with `replace: true`, so that another model tries. If that one says the same, send a high score for both ids; otherwise models that are right to answer nothing lose their rating.

**Marks by a strong model (`judge`).** A client's own check mostly sees form, and then every model gets about the same score. Send `"judge": {"sample": 0.02, "criteria": "what matters most, optional"}` with your tasks and Lintello marks about 1 answer in 50 itself: an extra `idle` task of priority 0, by a free `large` model that did not write the answer (nor the same model at another provider), under your task's own `providers`, `exclude_providers` and `data` rules. The judge sees the assignment and the answer and is told that a longer answer is not a better one. A model that already has 60 marks for the `kind` from the last 3 days, those still waiting for a judge included, gets no new ones for now, whatever your `sample`: free judges are scarce, and newer models need them more.

* Marks are kept apart from your score (`GET /models/performance`, `by_kind.<kind>.judged`: mean 0–1 and number) and do not count for `min_quality`.
* `GET /models/judged[?kind=&model=&limit=100]` lists the marks of your own answers one by one, newest first: `task_id`, `model`, `mark` (0–1), `flaws` (the judge's reason), `answer_chars`, `your_score`, `judged_by`, and for 7 days `answer`, the marked text itself, even if you have acknowledged or replaced the task. Tasks without `judge` keep no copy.
* They decide who goes first once a model has 10 marks for the `kind`: its `fitness` is multiplied by its mark relative to the best marked model. A model with fewer marks counts as average. As before, this blocks nobody: when the better model is busy or out of quota, another one runs.
* Check the marks against your own reference before you rely on them (`GET /models/judged`). For prose they are useful; for a structure-labelling task with block numbers they did not follow a reference at all (18 answers, correlation -0.16). Leave `judge` out for such kinds.
* Answers with more than 60,000 characters of text around them are not marked. If no judge is free within a day, there is no mark.

## 8a. Sharing between clients

A free slot goes to the task with the highest score: mode first (`interactive` always, then `normal` before `idle` at equal priority), plus `priority` (0–100), plus 2 per hour of waiting (at most 60), minus up to 150 times the client's share of the calls started in the last hour (weighted: a client with weight 2 may use twice as much; Lintello's own marks and exams have weight 0.05, about 2 % of a busy client's calls). In practice:

* two clients with equal backlogs get half each, whoever submitted first and however many tasks each has;
* a backlog that is more than a day old gets about 70 %, a new client about 30 %, moving to half each as the new tasks age;
* a client alone gets everything; nothing is held back for clients that ask for nothing;
* calls to upstream APIs and calls to models are counted separately.

**Your own ceiling.** `PUT /me/limits` with `{"idle_per_day": 2000}`: at most that many of your `idle` model tasks start per 24 hours (rolling), the rest stay queued and say so in `waiting`. `normal`, `interactive` and upstream tasks do not count. `null` removes it. Fair share looks at the last hour only, so a client alone at night can use up a daily limit; set a ceiling to leave part of it for others.

**Sizing a job.** `GET /capacity?within=86400&mode=idle&kind=write&min_tier=medium&tokens_per_call=5000` answers with `you`: `share` (by weight, among the clients with queued work or at least 10 calls in the last hour), `calls` (your part of what `idle` work may use, your ceiling included), `queued`, and `done_last_hour` and `done_last_24h`, what really got done. `calls` is for the whole horizon (`within_s`) and an upper limit. Ask for a full day: most limits are per day, so one hour's `calls` can hold most of a day's budget and is **not** a rate per hour. Once you have some history, trust what got done over the forecast.

A large backlog can be submitted at once: with 100,000 queued tasks (simulated, 18 KB prompts) one scheduler pass takes about 0.1 s.

## 9. Discovering what is available

`GET /models?available=true&needs=vision&min_tier=medium&context_tokens=60000` returns each model with `declared_context`, `effective_context` (learned), `features`, `accounts` with live `quota`, `observed` statistics and `fits` (could it take that task now-ish). `kind` is `llm` or `http`. Filters are optional.

Each account entry also gives `held_until` with its `held_reason` (`429` = busy for a minute; `auth` = key rejected, 1 h, or no credit, 24 h; `model_gone` = retired, `no_quota` = no free quota and `no_access` = this model is closed to the account, all 24 h) and `max_concurrency`: **one call in flight per account** unless stated otherwise (`nvidia` has 22; `idle` work leaves the last of several slots to `normal` and `interactive` tasks), so parallelism is bounded by the number of accounts, whatever the number of queued tasks. The slot goes to the most important task that any model of the account can start; for equal tasks a model that is as good and at least twice as fast goes first. `GET /quota` shows `held_reason` too.

### 9a. How much can I submit? `GET /capacity`

`GET /api/v1/capacity?within=3600&tokens_per_call=1500` forecasts the calls the free tiers can serve in the next `within` seconds (60 s to 7 days), per tier and per model:

* `calls`: what the limits allow (smallest of the request and token limits, rolling windows giving units back as they leave, limits that refill evenly such as Groq's one request per 14.4 minutes, fixed windows refilling at their reset time, intervals ticking; a hold, the adaptive back-off's safe interval and one-call-at-a-time cap it further). `limited_by` says which limit binds.
* `committed`: queued work of **all clients**, assigned the way the matcher assigns it (cheapest sufficient model first), so two clients do not plan on the same slack.
* `free`: `calls - committed`, also limited by what is left of an account's shared budget. Models of one account share its budget, so per-model and per-tier figures are each a maximum and must not be added up; `totals` counts every account once. `totals.queued_not_covered` is queued work the horizon cannot cover.
* `by_provider`: the same per provider, with its declared `trains_on_inputs`; these figures do add up to `totals`.
* `&data=no_training` counts only what a task with that data policy may use (default `data=any`), so the cost of the policy is the difference between two numbers.

* `&mode=` leaves out what that mode must keep free: `idle` (default, as for tasks), `normal`, or `interactive` for the whole budget. `&kind=write` leaves out models that never gave a usable answer for that kind, `&min_tier=medium` the smaller ones. `you` is your own part (section 8a).

Cached for 45 s (`computed_at`, `age_s`, `cache_ttl_s`): polling faster only returns the same answer. It is an estimate (one call per task, no new submissions, no retries), so `free` is an upper bound. Pick `expires_at` from it: if `free` for your tier over 24 h is 300 and you have 400 items, about 100 will expire.

### 9b. Canaries: models are tested before you meet them

Once a day per model and account (weekly on an account with a monthly budget; `INTELLO_CANARY_HOURS`, 0 = off), on idle budget, Lintello asks a small synthetic question with one right answer. It never contains client text. A model that gives two wrong or no answers (within 120 s) in a row, or that the provider reports as retired (`model_gone`) or without any free quota (`no_quota`), is **blocked from matching until a canary passes**; `explain` and `validate` then show the reason `canary_failed`, and when a task names only such models the `summary` (and `waiting` in the task's view) says so; the task stays queued in case one recovers. A model with `"probation": true` in the registry is not matched before its first pass (reason `probation`). The last result is in `GET /models` under `accounts[].canary`, and the runs are in the ledger as `kind: "canary"`. A 429 or a rejected key says nothing about the model and is not counted. It checks that a model answers, follows an instruction and returns valid JSON; it does not test vision or long inputs.

Operator: `DELETE /api/v1/admin/holds/{account}?model=...` lifts a hold early, together with the pause that began with the same refusal, for example after topping up credit (an account without credit is otherwise parked for 24 h). `POST /api/v1/admin/claims/{account}` says that a person has claimed the day's allowance on the provider's site (AetherComputee, after 18:30 UTC): the banner on the overview page goes away until the next reset, and holds are lifted.

### 9c. The custodian: the model list is reviewed every day

Once a day (`INTELLO_CUSTODIAN_HOURS`, 0 = off) Lintello lists what each provider offers (this uses no completion quota) and compares it with its registry:

* a **new free model** is added on probation, at most 4 per provider per run and 12 in total; you can be matched to it only after a canary has passed. Its tier is at most `medium`, because a name proves nothing about quality;
* a model that is **no longer free** is disabled at once (reason `no_longer_free`), and enabled again if it becomes free;
* a model that is no longer listed, or whose context window changed, is reported; the canary decides whether it still works;
* every free model that a provider did not list the day before is reported under `new_listed`, also when it is not added: NVIDIA and Munito list no context size, and all of Kilo's models share one allowance, so a person decides there;
* a model it added that fails for a week is dropped and not retried for a month.

It also reads the public list [awesome-free-llm-apis](https://github.com/amardeeplakshkar/awesome-free-llm-apis) and reports, under `public_list`, the providers that are new, changed or gone since the last run, which ones Lintello uses, and which of the others need no key (`no_key`, guessed from the wording). This is for a person to follow up: the list never adds a provider and Lintello never calls an address from it. In the same way it reads, under `tested_list`, [awesome-freellm-apis](https://github.com/open-free-llm-api/awesome-freellm-apis), whose authors call the models every few days (`answered`: how many did), and under `topic` the repositories of the GitHub topic [free-llm-models](https://github.com/topics/free-llm-models), so that a new list is noticed.

**The steward.** Up to 3 times a day (`INTELLO_STEWARD_PER_DAY`, 0 = off) the custodian gives the measurements of the last 30 days, the state of the accounts, the public list and its own earlier decisions to a `large` free model and asks what to change. The question is an ordinary `idle` task of the client `custodian`: free, within the same quotas, and after your work. It contains no client text. The model only proposes; the code decides:

* only models that the custodian added can change; for curated ones it can only give advice;
* `raise` needs 20 runs, 90 % success and an exam (below) at least as good as the median of the `large` models that a person chose; from `lite` to `medium` a mean client score of 0.85 over 10 scored runs also does; `lower` and `drop` need 10 runs with poor results; server errors and timeouts are left out of these figures (`no_answer`), because they are the provider's trouble; at most 3 changes per answer. Your `score` feedback is therefore what moves models up and down;
* every decision, made or refused, is kept with its figures under `steward` in `GET /models/changes`, together with the advice for the operator.

**The exam.** Client scores say that an answer was usable, not that the model can think. So each model sits three papers of 13 small reasoning problems (then one a month), made fresh each time with answers computed by Lintello. A paper is an `idle` task of priority 0 and there are at most four an hour. They normally come after your work; when one client has most of the last hour's calls, a paper may go ahead of its backlog, as any other client's task would (*Sharing between clients*), otherwise a permanent backlog would stop them for good. Marks are under `exam` in `GET /models/changes`; they count for tiers only, the matcher does not use them.

`GET /models/changes` shows what it did (last 30 runs) and `POST /admin/custodian/run` runs it now. So model names can come and go: prefer `min_tier`, `needs` and `providers` over fixed `models` lists where you can. Entries curated in `config/models.json` are never edited; a person promotes a model by adding it there.

## 10. Errors

HTTP body: `{"error": {"code", "message", …}}`.

| Status | `code` | Meaning |
|---|---|---|
| 400 | `invalid_json` | body is not JSON |
| 401 | `unauthorized` | key required/unknown (only when `INTELLO_TASK_AUTH=key`) |
| 403 | `inline_only` | `input.ref`, `callback` and `upstream` are refused on requests with the header `X-Intello-Inline-Only`, which a proxy sets for a client outside the LAN |
| 404 | `not_found` | no such task for your client (tasks are private to a client) |
| 409 | `key_conflict` · `task_running` · `not_queued` · `not_final` | idempotency conflict; cannot change/cancel a running task |
| 413 | `input_too_large` · `batch_too_large` | use `input.ref`; max 500 per batch |
| 422 | `invalid_task` | field error (message says which) |
| 422 | `no_capable_model` | nothing configured can ever serve it; body has `failed_constraint` (`needs`, `min_tier`, `context_tokens`, `tokens_per_minute`, `max_cost_usd`) and `closest_model` |
| 422 | `unknown_upstream` · `input_ref_unsafe` · `callback_url_unsafe` · `invalid_cursor` | |
| 429 | `client_cap` | your daily task cap (if one was set) |

## 11. Testing your integration

1. **Dry run first:** `POST /tasks/validate` with your real payload shows what it normalises to, which models qualify, and whether one has a slot now. No quota is used.
2. **Smoke test:** `python3 tools/lintello_smoke.py http://192.168.3.27:8100 --client my-project` (stdlib only, ~2 real model calls). Add `--callback-url http://you:port/hook` to test your signature code, or `--upstream google-books --path /books/v1/volumes --query q=isbn:9780141036144`.
3. **Callback receiver:** `POST /tasks/test-callback {"url": …}` sends one signed `task.test` event. Your handler should return 2xx.
4. **Fake server while building:** the formats above are stable; implement your client against a stub that returns the result object, then switch the base URL.
5. **Use a per-project client name** (`X-Intello-Client`) so stats, isolation and fair-share work per project.
6. **Idempotency keys:** derive `key` from your own record id (`book-4821/ch-07`); resubmitting after a crash returns the existing task.
7. **Backfills:** submit with `mode: idle`, a generous `expires_at`, and use `POST /tasks/batch`; they will trickle through spare capacity without hurting interactive work.

## 12. Current deployment notes

- Providers with keys on the service: Groq, Google (two keys = two independent quotas), Cohere, Cloudflare Workers AI, OpenRouter (`:free` models), Munito, Kilo (no key), Agnes, Z.ai, Merkium, dl.new, OpenTyphoon, AetherComputee, Token Harbor and Kado (since 2026-12-29, on probation until their test calls pass), Requesty (since 2026-12-30, only Nemotron 3 Ultra, 200 calls a day), FreeInference (since 2026-12-30, GLM 5.3 Flash with vision, about 4,000 chapter summaries a day), Vaaya (since 2026-12-30, DeepSeek V4.1 Flash, 200,000 tokens a day, does not train on prompts), Uncensored Labs (since 2026-12-30, Muse Glimmer 1.5 with vision, 9 calls a minute), Malibu (since 2026-12-30, GPT-6 Luna, 25 calls a day), NVIDIA (hosted trial models; terms are for evaluation, limits unpublished), Mistral. The **Mistral key currently returns HTTP 402 (no credit)**, so its account is parked; check `held_until` in `GET /quota`.
- Declared limits and reset times are unverified except where `source` is `header` (Groq). Google and OpenRouter send no rate-limit headers, so their counts are local.
- The header probe makes one 1-token call per LLM account every 6 hours (`INTELLO_PROBE_HOURS`, 0 = off).
- The old synchronous routes report their usage and provider headers to the same gate when the full application runs; the lean deployment has no synchronous routes.
- State survives restarts (`/data` volume): tasks, events, quota counts and the last provider headers.
