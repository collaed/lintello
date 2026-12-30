# Model capabilities and limit strategies

Enumerated 2026-12-24 with `python -m intello.discover` (read-only *list models* calls; no completion quota used), then curated into `config/models.json`.

**Reading the data.** Context window, modalities and prices come from each provider's own listing. Tool and reasoning flags are shown only where the listing states them. `json` is not listed per model: Intello delivers it for every text model by validating the answer against the schema and retrying once, so the registry adds it at load time. **No listing exposes rate limits.** The limits below are *declared* (earlier Intello values, the figures in the feature request, and conservative defaults). Provider response headers overwrite them at runtime, and reset times are the least certain part: verify them per account.

## Limit strategies

Free allotments differ in shape, so the quota gate models each limit as a rule and each rule decides when capacity counts as *idle*:

| Mode | Example | Behaviour | Idle capacity means |
|---|---|---|---|
| `fixed` | 1000 req/day, resets 00:00 America/Los_Angeles | Budget resets at a known wall-clock time | Budget left near the reset is lost. Pressure rises as `remaining / time-to-reset` rises, so idle work is spent late in the window and the interactive reserve is protected early. |
| `rolling` | 100 req/day (one per 864 s) | Window slides; capacity refills continuously | Only a nearly full bucket wastes anything. Idle work runs when the bucket is above the pressure threshold: 24 %, plus 40 % of the share other modes used over the last day, at most `idle_pressure_threshold` (48 %). |
| `interval` | 1 request per 1000 s | Minimum spacing between calls | Every elapsed interval is lost if unused, so a ready slot is always idle capacity (still subject to the interactive reserve). |
| tokens | 8000 tok/min | Same modes, counted in tokens | A task must fit the remaining tokens now, otherwise it waits for refill. |

A model can carry several rules (for example daily requests plus per-minute tokens); the gate allows a call only if every rule allows it, and it checks account-level rules too (Cloudflare's daily allowance, counted in its own unit: `unit: credits`, with the account's `credits_per_m_tokens` per model, OpenRouter's `:free` cap and Cohere's monthly trial cap span all models of the account). Unknown limits default to 100 requests/day rolling so an unverified model cannot be drained.

## Providers and keys

| Provider | Key | Chat models found | Free allotment | Routable now |
|---|---|---|---|---|
| groq | `GROQ_API_KEY` | 4 | yes | 3 |
| google | `GOOGLE_API_KEY, GOOGLE_API_KEY_2` | 36 | yes (one quota per key) | 7 |
| mistral | `MISTRAL_API_KEY` | 25 | yes | 5 |
| cohere | `COHERE_API_KEY` | 17 | trial key | 4 |
| cloudflare | `CLOUDFLARE_API_KEY + ACCOUNT_ID` | 27 | yes (account-wide) | 10 |
| openrouter | `OPENROUTER_API_KEY` | 429 | `:free` models | 7 |
| nvidia | `NVIDIA_API_KEY` | 19 | credits | no |
| nanogpt | `NANOGPT_API_KEY` | 587 | no (pay-per-use) | no |
| deepseek | `DEEPSEEK_API_KEY` | 2 | no | no |
| xai | `XAI_API_KEY` | 6 | no | no |
| openai | `OPENAI_API_KEY` | 49 | no | no |
| anthropic | `ANTHROPIC_API_KEY` | no key | no | no key |

Anthropic: only a placeholder key exists. NVIDIA: the listing gives no context window, so none of its 19 chat models is routable until a context size is verified.

## Account limits (declared)

| Account | Provider | Keys tried (first set wins) | Account-level rules |
|---|---|---|---|
| groq | groq | GROQ_API_KEY | per-model only |
| google-1 | google | GOOGLE_API_KEY, GEMINI_API_KEY | per-model only |
| google-2 | google | GOOGLE_API_KEY_2 | per-model only |
| mistral | mistral | MISTRAL_API_KEY | 30 req/minute rolling; 500000 tok/minute rolling |
| cohere | cohere | COHERE_API_KEY | 20 req/minute rolling; 1000 req/month fixed (reset 00:00 UTC) |
| cloudflare | cloudflare | CLOUDFLARE_API_KEY | 9800 credits (neurons)/day fixed (reset 00:00 UTC); 10,000 are free, more is billed on a paid plan |
| openrouter | openrouter | OPENROUTER_API_KEY | 1000 req/day fixed (reset 00:00 UTC); 20 req/minute rolling |
| kilo | kilo | none needed | 110 req/hour rolling (about 120 per IP address allowed, measured) |
| munito | munito | MUNITO_API_KEY | per-model only; free tier at low priority, nothing is billed without credit on the account |
| agnes | agnes | AGNES_API_KEY | 20 req/minute rolling, 1000 req/day fixed (both measured: it resets at 00:00 UTC); only `agnes-3.0-flash` is free |
| zai | zai | ZAI_API_KEY | per-model only: 40 (glm-4.7-flash) and 25 (glm-4.5-flash) req/minute, measured, often overloaded |
| merkium | merkium | MERKIUM_API_KEY | one request every 2 s; Charon and Neptune are free, Ceres is not |
| dlnew | dlnew | DLNEW_API_KEY | 90000 tok/day fixed (reset 00:00 UTC), a seventh of the weekly allowance |
| opentyphoon | opentyphoon | OPENTYPHOON_API_KEY | 20 req/minute rolling, 6 at once (stated 200 a minute; 13 measured) |
| aethercomputee | aethercomputee | AETHERCOMPUTEE_API_KEY | 4 req/minute rolling (stated 5, all models together), 1600000 tok/day fixed (reset 18:30 UTC); the owner claims the allowance by hand each day |
| tokenharbor | tokenharbor | TOKENHARBOR_API_KEY | 15 req/hour rolling (stated 1,800, but it pauses the model after a burst), 107 thousandths of a dollar at list price/day fixed (reset 17:30 UTC), a seventh of the measured weekly allowance |
| kado | kado | KADO_API_KEY | 1000 req/day and 2000000 tok/day fixed (reset 00:00 UTC), 60 req/hour rolling to spread them |
| requesty | requesty | REQUESTY_API_KEY | 200 req/day fixed (reset 00:00 UTC assumed), 20 req/minute rolling, one at a time; only models priced at 0 are free |
| freeinference | freeinference | FREEINFERENCE_API_KEY | 7900 thousandths of a dollar at list price/day fixed (reset 00:00 UTC; $8.00 stated in every answer), one at a time |
| vaaya | vaaya | VAAYA_API_KEY | 195000 tok/day fixed (200,000 stated; reset 18:30 UTC), 25 req/minute rolling (30 stated); only the `:free` models |
| uncensoredlabs | uncensoredlabs | UNCENSOREDLABS_API_KEY | 9 req/minute rolling (10 stated), two at a time; only the `:free` models |
| malibu | malibu | MALIBU_API_KEY | 25 req/day fixed (reset 00:00 UTC) over all `-free` models |

## Routable models (`config/models.json`)

Tier is curated by hand: lite < medium < large. A model listed under two accounts (Google) has two independent quotas and counts as two slots.

| Model | Provider id | Tier | Context | Max out | Features | Accounts | Model-level rules |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b@groq | `openai/gpt-oss-120b` | large | 131k | 65k | json, reasoning, text, tools | groq | 100 req/day rolling; 8000 tok/minute rolling |
| gpt-oss-20b@groq | `openai/gpt-oss-20b` | medium | 131k | 65k | json, reasoning, text, tools | groq | 100 req/day rolling; 8000 tok/minute rolling |
| qwen3.8-27b@groq | `qwen/qwen3.8-27b` | medium | 131k | 16k | json, reasoning, text, tools, vision | groq | 100 req/day rolling; 8000 tok/minute rolling |
| gemini-3.1-flash-lite | `gemini-3.1-flash-lite` | lite | 1.0M | 65k | json, text, tools, vision | google-1, google-2 | 500 req/day fixed (reset 00:00 America/Los_Angeles); 15 req/minute rolling; 250000 tok/minute rolling |
| gemini-3.5-flash | `gemini-3.5-flash` | medium | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | 20 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute rolling; 250000 tok/minute rolling |
| gemini-2.5-flash | `gemini-2.5-flash` | medium | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | shares the limits of gemini-3.5-flash-lite: 500 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute rolling; 250000 tok/minute rolling |
| gemini-3.5-flash-lite | `gemini-3.5-flash-lite` | lite | 1.0M | 65k | json, text, tools, vision | google-1, google-2 | on probation; assumed 500 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute; 250000 tok/minute |
| gemini-3.6-flash | `gemini-3.6-flash` | medium | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | on probation; assumed 20 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute; 250000 tok/minute |
| gemini-3.7-flash | `gemini-3.7-flash` | medium | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | on probation; assumed 20 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute; 250000 tok/minute |
| gemini-3.8-flash | `gemini-3.8-flash` | medium | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | on probation; assumed 20 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute; 250000 tok/minute |
| gemma-4-31b-it@google | `gemma-4-31b-it` | medium | 262k | 32k | json, text, vision | google-1, google-2 | 250 req/day fixed (reset 00:00 America/Los_Angeles); 10 req/minute rolling; 250000 tok/minute rolling |
| gemini-3.1-pro | `gemini-3.1-pro-preview` | large | 1.0M | 65k | json, reasoning, text, tools, vision | google-1, google-2 | 50 req/day fixed (reset 00:00 America/Los_Angeles); 5 req/minute rolling; 250000 tok/minute rolling |
| nemotron-3.5-super-vl@nv | `nvidia/nemotron-3.5-super-vl-120b-a12b` | large | 262k | 32k | json, reasoning, text, tools, vision | nvidia | on probation; account-level (our ceiling: 30 req/minute, 5000 req/day) |
| nemotron-3.5-lightning@nv | `nvidia/nemotron-3.5-lightning-30b-a3b` | medium | 262k | 32k | json, reasoning, text, tools | nvidia | on probation; account-level (our ceiling: 30 req/minute, 5000 req/day) |
| nemotron-3-nano-omni@nv | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | medium | 256k | 32k | json, reasoning, text, tools, vision | nvidia | on probation; account-level (our ceiling: 30 req/minute, 5000 req/day) |
| qwen4-35b-a3b@nv | `qwen/qwen4-35b-a3b` | medium | 262k | 32k | json, text, tools, vision | nvidia | on probation; account-level (our ceiling: 30 req/minute, 5000 req/day) |
| laguna-xs-2.1@nv | `poolside/laguna-xs-2.1` | lite | 131k | 32k | code, json, text | nvidia | on probation; account-level (our ceiling: 30 req/minute, 5000 req/day) |
| ministral-8b | `ministral-8b-latest` | lite | 262k | ? | json, text, tools, vision | mistral | account-level |
| mistral-small | `mistral-small-latest` | medium | 262k | ? | json, reasoning, text, tools, vision | mistral | account-level |
| codestral | `codestral-latest` | medium | 256k | ? | code, json, text, tools | mistral | account-level |
| mistral-medium | `mistral-medium-latest` | large | 262k | ? | json, reasoning, text, tools, vision | mistral | account-level |
| magistral-medium | `magistral-medium-latest` | large | 262k | ? | json, reasoning, text, tools, vision | mistral | account-level |
| command-r7b | `command-r7b-12-2024` | lite | 132k | ? | json, text | cohere | account-level |
| command-a-vision | `command-a-vision-07-2025` | medium | 128k | ? | json, text, vision | cohere | account-level |
| command-a | `command-a-03-2025` | large | 288k | ? | json, text | cohere | account-level |
| command-a-reasoning | `command-a-reasoning-08-2025` | large | 288k | ? | json, reasoning, text | cohere | account-level |
| granite-4.0-h-micro@cf | `@cf/ibm-granite/granite-4.0-h-micro` | lite | 131k | ? | json, text, tools | cloudflare | account-level |
| gpt-oss-20b@cf | `@cf/openai/gpt-oss-20b` | medium | 128k | ? | json, reasoning, text, tools | cloudflare | account-level |
| gpt-oss-120b@cf | `@cf/openai/gpt-oss-120b` | large | 128k | ? | json, reasoning, text, tools | cloudflare | account-level |
| qwen3.8-27b@cf | `@cf/qwen/qwen3.8-27b` | medium | 262k | ? | json, reasoning, text, tools, vision | cloudflare | account-level |
| gemma-4-26b@cf | `@cf/google/gemma-4-26b-a4b-it` | medium | 256k | ? | json, reasoning, text, tools, vision | cloudflare | account-level |
| llama-4-scout@cf | `@cf/meta/llama-4-scout-17b-16e-instruct` | medium | 131k | ? | json, text, tools, vision | cloudflare | account-level |
| mistral-small-3.1@cf | `@cf/mistralai/mistral-small-3.1-24b-instruct` | medium | 128k | ? | json, text, tools, vision | cloudflare | account-level |
| glm-4.7-flash@cf | `@cf/zai-org/glm-4.7-flash` | medium | 131k | ? | json, reasoning, text, tools | cloudflare | account-level |
| llama-3.3-70b@cf | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | large | 24k | ? | json, text, tools | cloudflare | account-level |
| qwen2.5-coder-32b@cf | `@cf/qwen/qwen2.5-coder-32b-instruct` | medium | 32k | ? | code, json, text | cloudflare | account-level |
| lfm-3-1.7b@or | `liquid/lfm-3-1.7b:free` | lite | 262k | 8k | json, reasoning, text, tools | openrouter | account-level |
| gemma-4-31b-it@or | `google/gemma-4-31b-it:free` | medium | 262k | 32k | json, reasoning, text, tools, vision | openrouter | account-level |
| intellect-4@or | `prime-intellect/intellect-4:free` | medium | 1.0M | 131k | json, reasoning, text, tools | openrouter | account-level |
| particle-1@or | `particle-ai/particle-1:free` | medium | 1.0M | 943k | json, reasoning, text, tools, vision | openrouter | account-level |
| glm-5.3@or | `z-ai/glm-5.3:free` | large | 1.0M | 943k | json, reasoning, text, tools | openrouter | account-level |
| nemotron-3-ultra@or | `nvidia/nemotron-3-ultra-550b-a55b:free` | large | 1.0M | 65k | json, reasoning, text, tools | openrouter | account-level |
| nemotron-3.5-super-vl@or | `nvidia/nemotron-3.5-super-vl:free` | large | 1.0M | 131k | json, reasoning, text, tools, vision | openrouter | account-level |
| beam-1.0@kilo | `reflection/beam-contributor` | medium | 1048k | 131k | json, reasoning, text, tools | kilo | account limit |
| solar-mini-4.5@kilo | `upstage/solar-mini-4-5-free` | medium | 524k | 131k | json, reasoning, text, tools | kilo | account limit |
| deepseek-v4.1-flash-1214@munito | `deepseek-ai/deepseek-v4.1-flash-1214` | medium | 256k | 65k | json, reasoning, text, tools, vision | munito | 2 req/minute, 252000 tok/minute rolling; 1000000 tok/day fixed (reset 00:00 UTC) |
| deepseek-v4.1-flash-1017@munito | `deepseek-ai/deepseek-v4.1-flash-1017` | medium | 256k | 65k | json, reasoning, text, tools, vision | munito | 200 req/minute, 460000 tok/minute rolling; 1000000 tok/day fixed (reset 00:00 UTC); offered until 2027-01-05 |
| glm-5.3-flash@munito | `zai-org/glm-5.3-flash` | medium | 256k | 65k | json, reasoning, text, tools, vision | munito | 10 req/minute, 165000 tok/minute rolling; 1000000 tok/day fixed (reset 00:00 UTC); offered until 2026-12-29 |
| inkling-2-mini@munito | `thinkingmachines/inkling-2-mini` | medium | 256k | 65k | json, reasoning, text, tools, vision | munito | 15 req/minute, 127500 tok/minute rolling; 4000000 tok/day fixed (reset 00:00 UTC); offered until 2027-01-05 |
| gemma-4-12b@munito | `google/gemma-4-12b` | lite | 32k | 8k | json, text, tools | munito | 20 req/minute, 46000 tok/minute rolling; 4000000 tok/day fixed (reset 00:00 UTC); offered until 2027-01-05 |
| agnes-3.0-flash | `agnes-3.0-flash` | lite | 512k | 64k | json, text, vision | agnes | on probation; adds about 4,100 tokens of its own to every prompt |
| glm-4.7-flash@zai | `glm-4.7-flash` | medium | 200k | 64k | json, text | zai | 40 req/minute, measured; on probation |
| glm-4.5-flash@zai | `glm-4.5-flash` | lite | 128k | 64k | json, text | zai | 25 req/minute, measured; on probation |
| charon-1.2@merkium | `charon-1.2` | lite | 1M | 16k | json, text | merkium | on probation |
| neptune-1.1@merkium | `neptune-1.1` | lite | 1M | 16k | json, text | merkium | on probation |
| deepseek-v4.1-flash-1214@dlnew | `deepseek/deepseek-v4.1-flash-1214` | medium | 1M | 64k | json, reasoning, text, vision | dlnew | on probation; about 25 calls a day |
| typhoon-v2.5-30b@opentyphoon | `typhoon-v2.5-30b-a3b-instruct` | lite | 128k | 16k | json, text | opentyphoon | on probation; slow, 20 to 95 s |
| glm-5.4@aether | `glm-5.4` | large | 200k | 128k | json, reasoning, text | aethercomputee | 200000 tok/day; on probation, often saturated |
| deepseek-v4.1-flash@aether | `deepseek-v4.1-flash` | medium | 200k | 128k | json, reasoning, text | aethercomputee | on probation |
| mimo-2.6-flash@aether | `mimo-2.6-flash` | lite | 200k | 128k | json, reasoning, text | aethercomputee | on probation |
| deepseek-v4.1-flash@tokenharbor | `deepseek-v4.1-flash:free` | medium | 1M | 64k | json, reasoning, text, vision | tokenharbor | on probation; about 190 calls a day |
| kado@kado | `kado` | medium | 128k | 16k | json, text, vision | kado | on probation; a router, the model behind it may change |
| nemotron-3-ultra@requesty | `nvidia/nemotron-3-ultra-550b-a55b` | large | 1M | 65k | reasoning, text, tools | requesty | on probation; exam 0.92 and 0.85 without reasoning, none finished with it |
| glm-5.3-flash@freeinference | `glm-5.3-flash` | medium | 1M | 131k | json, reasoning, text, tools, vision | freeinference | on probation; 0.82 on seven of our own tasks (super-vl@nv 0.79, nano-omni@nv 0.42), about 2 thousandths of a dollar each |
| deepseek-v4.1-flash@vaaya | `deepseek/deepseek-v4.1-flash:free` | medium | 1M | 16k | json, reasoning, text, tools | vaaya | on probation; 0.82 on seven of our own tasks, about 36 of those a day |
| muse-glimmer-1.5@uncensoredlabs | `muse-glimmer-1.5-abliterated:free` | medium | 262k | 32k | json, reasoning, text, tools, vision | uncensoredlabs | on probation; 0.71 on seven of our own tasks (another judge than for the ones above) |
| gpt-6-luna@malibu | `gpt-6-luna-free` | large | 128k | 32k | json, reasoning, text, tools | malibu | on probation; 0.79 by the same judge as Muse |
| glm-5.3-flash@aether | `glm-5.3-flash` | medium | 200k | 128k | json, reasoning, text | aethercomputee | on probation |

## Free-allotment models discovered but not enabled

Previews, near-duplicates and special-purpose models. Enable by adding an entry to `config/models.json`.

- **cloudflare** (13): `@cf/cloudflare/clairic-flash` (65k), `@cf/meta/llama-guard-3-8b` (131k), `@cf/mistral/mistral-7b-instruct-v0.2-lora` (15k), `@cf/utter-project/eurollm-9b-it` (32k), `@cf/cloudflare/clef` (65k), `@cf/cloudflare/clairic` (65k), `@cf/cloudflare/clef-2` (65k), `@cf/swiss-ai/apertus-v1.5-8b` (262k), `@cf/cloudflare/clef-omni` (65k), `@cf/aisingapore/gemma-sea-lion-v4-27b-it` (128k), `@cf/meta/llama-3.2-11b-vision-instruct` (128k), `@cf/daily-co/phonellm-mini-alpha-2` (262k), `@cf/cloudflare/clef-flash` (24k)
- **cohere** (13): `c4ai-aya-expanse-32b` (128k), `c4ai-aya-vision-32b` (16k), `command-a-plus-05-2026` (436k), `command-a-translate-08-2025` (8k), `command-r-08-2024` (128k), `command-r-plus-08-2024` (128k), `command-r7b-arabic-02-2025` (128k), `north-mini-code-1.0` (436k), `north-small-translate-1.0` (32k), `tiny-aya-earth` (8k), `tiny-aya-fire` (8k), `tiny-aya-global` (8k), `tiny-aya-water` (8k)
- **google** (29): `gemma-4-26b-a4b-it` (262k), `gemini-flash-latest` (1.0M), `gemini-flash-lite-latest` (1.0M), `gemini-pro-latest` (1.0M), `gemini-3-flash-preview` (1.0M), `gemini-3.1-pro-preview-customtools` (1.0M), `gemini-3.1-flash-lite-preview` (1.0M), `nano-banana-pro-preview` (131k), `gemini-nano-banana-2.1` (65k), `gemini-nano-banana-3` (131k), `gemini-3.5-flash-lite` (1.0M), `gemini-omni-flash-preview` (131k), `gemini-omni-1.1-flash` (131k), `gemini-omni-1.2-flash` (131k), `gemini-3.6-flash` (1.0M), `gemini-3.7-flash` (1.0M), `gemini-3.8-flash` (1.0M), `gemini-4-argon` (1.0M), `gemini-4-carbon` (1.0M), `gemini-4-hydrogen` (1.0M), `gemini-4-neon` (1.0M), `gemini-helium` (1.0M), `gemini-4-helium` (1.0M), `gemini-2.5-computer-use-preview-10-2025` (131k), `antigravity-preview-05-2026` (1.0M), `antigravity-preview-09-2026` (1.0M), `antigravity-preview-latest` (1.0M), `deep-research-max-preview-04-2026` (1.0M), `deep-research-preview-04-2026` (1.0M)
- **groq** (1): `allam-2-7b` (4k)
- **mistral** (20): `codestral-2508` (256k), `mistral-code-latest` (256k), `mistral-code-fim-latest` (256k), `ministral-14b-2512` (262k), `ministral-14b-latest` (262k), `ministral-3b-2512` (131k), `ministral-3b-latest` (131k), `ministral-8b-2512` (262k), `mistral-medium` (262k), `mistral-medium-3-5` (262k), `mistral-medium-3.5` (262k), `mistral-medium-3` (262k), `mistral-medium-2604` (262k), `mistral-vibe-cli-latest` (262k), `mistral-vibe-cli-with-tools` (262k), `mistral-small-2603` (262k), `mistral-vibe-cli-fast` (262k), `magistral-small-latest` (262k), `voxtral-small-2507` (32k), `voxtral-small-latest` (32k)
- **nvidia** (19): `bigcode/starcoder2-15b` (?), `google/gemma-3-12b-it` (?), `google/gemma-3-4b-it` (?), `minimaxai/minimax-m3.1-flash` (?), `moonshotai/kimi-k3.1-pro` (?), `nvidia/cosmos-reason2-8b` (?), `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (?), `nvidia/nemotron-3-ultra-550b-a55b` (?), `nvidia/nemotron-3.5-bolt-e4b` (?), `nvidia/nemotron-3.5-lightning-30b-a3b` (?), `nvidia/nemotron-3.5-super-vl-120b-a12b` (?), `nvidia/riva-translate-4b-instruct-v2` (?), `perplexity-ai/pplx-decider-v1.3` (?), `poolside/laguna-xs-2.1` (?), `qwen/qwen4-35b-a3b` (?), `stepfun-ai/step-5-preview` (?), `thinkingmachines/inkling-2-mini` (?), `thinkingmachines/inkling-2-small` (?), `z-ai/glm-5.3-flash` (?)
- **openrouter**: 410 models; input from $0.000017/1k (`openai/gpt-oss-20b`) to $0.0300/1k (`openai/gpt-5.4-pro`).

## Pay-per-use catalogs

Never used unless a task sets `max_cost_usd` above 0 and a priced model is added to the registry.

- **nanogpt**: 587 models; input from $0.000020/1k (`meta-llama/llama-3.1-8b-instruct`) to $0.0300/1k (`universal-summarizer`).
- **openai**: 49 models; the listing has no prices, add them before enabling.
- **deepseek**: 2 models; the listing has no prices, add them before enabling.
- **xai**: 6 models; input from $0.001250/1k (`grok-4.20-0309-non-reasoning`) to $0.0020/1k (`grok-4.7`).
- **openrouter**: 410 models; input from $0.000017/1k (`openai/gpt-oss-20b`) to $0.0300/1k (`openai/gpt-5.4-pro`).

Regenerate: `python -m intello.discover` refreshes `config/models.discovered.json`; edit `config/models.json` for tiers, limits and reset times.
