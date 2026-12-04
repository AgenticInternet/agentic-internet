# OpenRouter Model Snapshot — 2026-12-05

## Verification

- Source: [OpenRouter model overview](https://openrouter.ai/docs/guides/overview/models) and the public [`GET /api/v1/models`](https://openrouter.ai/api/v1/models) endpoint (no API key required).
- Live inventory: 474 models at review time (2026-12-05).
- Static project aliases: 65 before this refresh, 72 after (65 − 7 removed + 14 added).
- The default `openrouter/anthropic/claude-opus-4.8` and the OpenRouter fallback (same ID) are live and unchanged.
- Every configured alias value (minus the `openrouter/` prefix) was checked against the live inventory: 0 missing.
- Procedure follows [Plan 002](../exec-plans/completed/2026-11-09-refresh-openrouter-models.md).

Static aliases are a curated offline fallback. Use `agentic-internet models --live` for the freshest inventory and capability metadata.

**Live agent generation was NOT run as part of this refresh.** Validation is metadata only (public model catalog); no provider requests, paid or free, were made, and no API key was used.

## Removed stale aliases

The following 7 aliases were absent from the live catalog and were removed:

| Alias | Former OpenRouter ID | Replacement |
|-------|----------------------|-------------|
| `gemini-2.5-pro` | `google/gemini-2.5-pro` | — (use `gemini-4-hydrogen` / `gemini-4-neon`) |
| `gemini-2.5-flash` | `google/gemini-2.5-flash` | — (use `gemini-3.5-flash`) |
| `grok-build-0.1` | `x-ai/grok-build-0.1` | — (use `grok-4.3`) |
| `mistral-medium-3.1` | `mistralai/mistral-medium-3.1` | — (use `mistral-medium-3.5`) |
| `kimi-k2` | `moonshotai/kimi-k2` | — (use `kimi-k2.5`) |
| `step-5-preview` | `stepfun/step-5-preview` | `step-5` |
| `solar-mini4` | `upstage/solar-mini4` | `solar-mini-4.5` |

## Curated additions

Prices are USD per million tokens (input / output) from the live snapshot. "Tools" means `tools` appears in `supported_parameters`.

| Alias | OpenRouter ID | Price in / out | Tools |
|-------|---------------|----------------|-------|
| `gpt-6.2-sol` | `openai/gpt-6.2-sol` | $2 / $10 | yes |
| `gemini-4-hydrogen` | `google/gemini-4-hydrogen` | $1.50 / $7.50 | yes |
| `gemini-4-neon` | `google/gemini-4-neon` | $3 / $15 | yes |
| `qwen4-max` | `qwen/qwen4-max` | $1.425 / $4.275 | yes |
| `qwen4-35b-a3b` | `qwen/qwen4-35b-a3b` | $0.06 / $0.36 | yes |
| `minimax-m4` | `minimax/minimax-m4` | $0.80 / $3.10 | yes |
| `glm-5.4` | `z-ai/glm-5.4` | $1.40 / $4.40 | yes |
| `step-5` | `stepfun/step-5` | $1 / $2.70 | yes |
| `solar-mini-4.5` | `upstage/solar-mini-4-5` | $0.01 / $0.04 | yes |
| `hy4-flash` | `tencent/hy4-flash` | $0.07 / $0.281 | yes |
| `ergo-1.0` | `amazon/ergo-1.0` | $1 / $3 | yes |
| `inkling-2-mini` | `thinkingmachines/inkling-2-mini` | $0.06 / $0.24 | yes |
| `flint-v1.1-free` | `recursive/flint-v1.1:free` | $0 / $0 | yes |
| `ernie-5.5-flash-free` | `baidu/ernie-5.5-flash-preview:free` | $0 / $0 | yes |

The LiteLLM-facing values in `ModelConfig.openrouter_models` prepend `openrouter/` to these provider IDs.

## Exclusion rule

To keep provider cost and routing predictable, new aliases exclude:

1. `-pro` variants (for example `openai/gpt-6.2-sol-pro`, `openai/gpt-6.2-astra-pro`).
2. `:batch` variants (for example `openai/gpt-6.2-sol:batch`, `google/gemini-4-neon:batch`).
3. Floating `~...-latest` router aliases (for example `~openai/gpt-sol-latest`, `~google/gemini-neon-latest`, `~anthropic/claude-opus-latest`), because their target changes without a repo change.
4. New premium tiers priced above $15 per million output tokens:
   - `openai/gpt-6.2-astra` — $8 / $40
   - `google/gemini-4-carbon` — $4 / $20

`tests/test_model_catalog.py` enforces the excluded aliases and asserts that no configured value contains `:batch` or `~`.

The rule applies to new additions. Existing aliases that predate it were kept unchanged, even where their live output price is above $15/M: `claude-opus-4.8` (default and fallback, $25), `claude-opus-4.5` ($25), `claude-opus-4.1` ($75), `gpt-chat-latest` ($30), `gpt-5.2-pro` ($168), `gemini-4-argon` ($20). Pruning them is follow-up work for the operator to decide.

## Static CLI catalog

- `science`: `step-5-preview` was replaced by `step-5`.
- `research`: added `gpt-6.2-sol`.
- `news`: added `gemini-4-hydrogen`.

Every static CLI entry still resolves through `settings.model.openrouter_models`; the parity test enforces this.

## ModelManager

`agentic_internet/agents/multi_model/model_manager.py` referenced none of the 7 removed IDs, so it is unchanged. Explicit aliases, including the new ones, resolve exactly through the central catalog.

## Verification commands

```bash
uv run --frozen ruff check agentic_internet tests
uv run --frozen ruff format --check agentic_internet tests
uv run --frozen mypy agentic_internet
uv run --frozen pytest -q
python3 .opencode/tools/golden_principles.py
uv lock --check
OPENROUTER_LIVE_TESTS=1 uv run --frozen pytest -q -m integration tests/test_openrouter_models.py
uv run --frozen agentic-internet models
```

Known issue, not fixed in this refresh: `agentic-internet models --list` prints nothing (exit code 0), and the same happens on `master`. The `--list` option defaults to `True` and has no off switch, so Typer/Click treats passing `--list` as setting it to `False`. Run `agentic-internet models` without the flag to see the static catalog.
