"""Parity tests for static and central OpenRouter model catalogs."""

from agentic_internet.config.settings import ModelConfig, settings


def test_static_cli_catalog_uses_central_aliases():
    from agentic_internet.cli import STATIC_MODEL_CATALOG

    configured = settings.model.openrouter_models
    for category, entries in STATIC_MODEL_CATALOG.items():
        assert entries, f"{category} should advertise at least one model"
        for entry in entries:
            assert entry["name"] in configured, f"{entry['name']} in {category} is not centrally configured"


def test_curated_recent_aliases_are_configured():
    recent = {
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        "gpt-6-luna",
        "claude-sonnet-5.5",
        "claude-haiku-5.5",
        "gemini-4-argon",
        "kimi-k3.1-pro",
        "qwen3.8-max-prime",
        "deepseek-v4.1-flash",
        "glm-5.3-prime",
        "mistral-large-4",
        "minimax-m3.1-flash",
        "step-5",
        "command-a-plus",
        "solar-mini-4.5",
        "perceptron-mk1.5",
        "lfm-3-1.7b",
        "lfm-3-1.7b-free",
        "nemotron-3.5-super-vl-free",
        "hy4",
        "particle-1",
        "openrouter-auto",
        "openrouter-auto-code",
        # 2026-12-05 snapshot additions
        "gpt-6.2-sol",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "qwen4-max",
        "qwen4-35b-a3b",
        "minimax-m4",
        "glm-5.4",
        "hy4-flash",
        "ergo-1.0",
        "inkling-2-mini",
        "flint-v1.1-free",
        "ernie-5.5-flash-free",
    }
    missing = recent - settings.model.openrouter_models.keys()
    assert not missing, f"Curated aliases missing: {sorted(missing)}"


def test_2026_12_05_additions_map_to_exact_ids():
    expected = {
        "gpt-6.2-sol": "openrouter/openai/gpt-6.2-sol",
        "gemini-4-hydrogen": "openrouter/google/gemini-4-hydrogen",
        "gemini-4-neon": "openrouter/google/gemini-4-neon",
        "qwen4-max": "openrouter/qwen/qwen4-max",
        "qwen4-35b-a3b": "openrouter/qwen/qwen4-35b-a3b",
        "minimax-m4": "openrouter/minimax/minimax-m4",
        "glm-5.4": "openrouter/z-ai/glm-5.4",
        "step-5": "openrouter/stepfun/step-5",
        "solar-mini-4.5": "openrouter/upstage/solar-mini-4-5",
        "hy4-flash": "openrouter/tencent/hy4-flash",
        "ergo-1.0": "openrouter/amazon/ergo-1.0",
        "inkling-2-mini": "openrouter/thinkingmachines/inkling-2-mini",
        "flint-v1.1-free": "openrouter/recursive/flint-v1.1:free",
        "ernie-5.5-flash-free": "openrouter/baidu/ernie-5.5-flash-preview:free",
    }
    configured = settings.model.openrouter_models
    for alias, model_id in expected.items():
        assert configured.get(alias) == model_id, f"{alias} should map to {model_id}"


def test_stale_aliases_absent_from_2026_12_05_snapshot_are_removed():
    stale = {
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "grok-build-0.1",
        "mistral-medium-3.1",
        "kimi-k2",
        "step-5-preview",
        "solar-mini4",
    }
    configured = settings.model.openrouter_models
    present = stale & configured.keys()
    assert not present, f"Stale aliases still configured: {sorted(present)}"


def test_pro_and_premium_variants_are_not_configured():
    configured = settings.model.openrouter_models
    excluded = {
        "gpt-6.1-terra-pro",
        "gpt-6.1-sol-pro",
        "gpt-6-luna-pro",
        "gpt-6.2-sol-pro",
        "gpt-6.2-astra-pro",
        "gpt-6.2-astra",
        "gemini-4-carbon",
    }
    present = excluded & configured.keys()
    assert not present, f"Excluded Pro/premium aliases configured: {sorted(present)}"
    excluded_ids = {
        "openrouter/openai/gpt-6.2-sol-pro",
        "openrouter/openai/gpt-6.2-astra-pro",
        "openrouter/openai/gpt-6.2-astra",
        "openrouter/google/gemini-4-carbon",
    }
    assert not excluded_ids & set(configured.values())


def test_batch_and_floating_router_aliases_are_not_configured():
    for alias, model_id in settings.model.openrouter_models.items():
        assert ":batch" not in model_id, f"{alias} uses a :batch variant"
        assert "~" not in model_id, f"{alias} uses a floating ~...-latest router alias"


def test_default_and_fallback_remain_in_central_catalog():
    config = ModelConfig()
    configured_ids = set(config.openrouter_models.values())
    assert config.name in configured_ids
    assert config.fallback_models["openrouter"] in configured_ids
    assert all(model_id.startswith("openrouter/") for model_id in configured_ids)
