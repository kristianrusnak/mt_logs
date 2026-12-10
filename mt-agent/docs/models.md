---
ai_marking: "Generated/modified by AI Kilo Code 7.8.18-gratex-027, used model gti-litellm/mimo-2.6-flash"
---

<!-- Generated/modified by AI Kilo Code 7.8.18-gratex-027, used model gti-litellm/mimo-2.6-flash -->

# Models available on the LiteLLM API key

Label: this document was generated and maintained by AI.

All chat models accessible to the workspace's `LITELLM_API_KEY` on the Gratex LiteLLM proxy (`https://litellm.gratex.ai/`), with context/output limits, modality support and reasoning-effort variants.

Snapshot: **2026-11-12** — 31 models. Regenerate with the `litellm` skill: `.kilo/skills/roo-common/litellm/scripts/sync_providers.py --list-models` (the same feed populates `provider.gti-litellm.models` in `.kilo/kilo.jsonc`).

## Summary

| Model | Context | Max output | Reasoning | Vision | PDF | Reasoning variants |
|---|---:|---:|:-:|:-:|:-:|---|
| `Gemma4-31b` | 131,072 | 16,384 | yes | yes | no | `low`, `medium`, `high` |
| `Qwen3-32b` | 131,072 | 16,384 | yes | yes | no | — |
| `azure/gpt-5-mini` | 400,000 | 128,000 | yes | yes | yes | `minimal`, `low`, `medium`, `high` |
| `azure/gpt-5.4` | 200,000 | 64,000 | yes | yes | yes | `none`, `low`, `medium`, `high`, `xhigh` |
| `azure/gpt-5.6-luna` | 300,000 | 128,000 | yes | yes | yes | `none`, `low`, `medium`, `high`, `xhigh`, `max` |
| `azure/gpt-6-luna` | 393,216 | 128,000 | yes | yes | yes | `low`, `medium`, `high` |
| `azure/gpt-6-sol` | 393,216 | 128,000 | yes | yes | yes | `low`, `medium`, `high` |
| `azure/gpt-6.1-sol` | 393,216 | 128,000 | yes | yes | yes | `low`, `medium`, `high` |
| `azure/gpt-6.1-terra` | 393,216 | 128,000 | yes | yes | yes | `low`, `medium`, `high` |
| `azure/gpt-image-1.5` | n/a | 32,768 | no | no | no | — |
| `deepseek-v4.1-flash` | 491,520 | 32,768 | yes | yes | no | `high`, `max` |
| `free_qwen3.6-27b` | 262,144 | 16,384 | yes | no | no | `low`, `medium`, `high` |
| `free_qwen3.6-35b-a3b` | 262,144 | 32,768 | yes | yes | no | `low`, `medium`, `high` |
| `glm-5.3` | 300,000 | 24,576 | yes | no | no | `low`, `high`, `max` |
| `glm-5.3-flash` | 491,520 | 32,768 | yes | yes | no | `low`, `high`, `max` |
| `google/claude-haiku-5-5` | 393,216 | 32,768 | yes | yes | yes | `high`, `max` |
| `google/claude-sonnet-5` | 393,216 | 32,768 | yes | yes | yes | `high`, `max` |
| `google/claude-sonnet-5-5` | 393,216 | 32,768 | yes | yes | yes | `high`, `max` |
| `google/gemini-2.5-flash` | 1,048,576 | 65,535 | yes | yes | yes | `low`, `medium`, `high` |
| `google/gemini-2.5-pro` | 1,048,576 | 65,535 | yes | yes | yes | `low`, `medium`, `high` |
| `google/gemini-3.1-flash-image` | 65,536 | 32,768 | no | no | no | `low`, `medium`, `high` |
| `google/gemini-3.8-flash` | 524,288 | 32,768 | yes | yes | yes | — |
| `google/gemini-4-argon` | 524,288 | 32,768 | yes | yes | yes | `low`, `medium`, `high` |
| `google/gemini-4-carbon` | 524,288 | 32,768 | yes | yes | yes | `low`, `medium`, `high` |
| `laguna-s-2.1` | 262,144 | 32,768 | yes | no | no | `low`, `medium`, `high` |
| `mimo-2.6-flash` | 393,216 | 32,768 | yes | yes | no | `low`, `medium`, `high` |
| `minimax-m2.5` | 196,608 | 32,768 | yes | no | no | — |
| `qwen3.6-35b-a3b` | 262,144 | 32,768 | yes | yes | no | — |
| `qwen3.8-27b` | 393,216 | 32,768 | yes | no | no | `low`, `medium`, `high` |
| `qwen3.8-flash-next` | 262,144 | 32,768 | yes | no | no | `low`, `medium`, `high` |
| `vision/Qwen3-32b-VL` | 131,072 | 16,384 | no | yes | no | — |

## Reasoning variants

Variants map to the provider's `reasoningEffort` parameter and are selectable as model variants (e.g. `mimo-2.6-flash:high`). Effort increases left → right:

`none` → `minimal` → `low` → `medium` → `high` → `xhigh` → `max`

- **`none`/`minimal`** — reasoning suppressed or floor level (where offered).
- **`low`/`medium`/`high`** — standard effort ladder; the most common set.
- **`xhigh`/`max`** — extended reasoning budgets, slower and more expensive.
- **— (no variants)** — model is exposed at a single fixed configuration.

## Columns

- **Context** — maximum input+output token window (tokens).
- **Max output** — maximum completion tokens (tokens).
- **Reasoning** — model streams reasoning traces (`reasoning_content` interleaved).
- **Vision** — accepts image inputs.
- **PDF** — accepts PDF inputs.

## Notes

- `azure/gpt-image-1.5` is an image-generation endpoint: no context window, no reasoning; max output falls back to a default 32768 (missing in LiteLLM metadata).
- Free-tier routes are prefixed `free_` (`free_qwen3.6-27b`, `free_qwen3.6-35b-a3b`).
- Full per-model provider entries (including `interleaved.field` and variant payloads) live in `.kilo/kilo.jsonc` under `provider.gti-litellm.models`.
