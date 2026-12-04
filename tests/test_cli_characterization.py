"""Characterization tests for CLI exit/output contracts (RTM-0).

These pin the CLI's current behavior, including known defects, using fake
agents and a fake multi-model system. No live providers, network, or API keys.
``tests/test_cli_use_cases.py`` already covers use-case and worker-override
routing; this module extends coverage to exit codes, output files, timeout and
``--workers`` forwarding.
"""

import json
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from agentic_internet import cli
from agentic_internet.agents.use_cases import get_use_case_recipe

runner = CliRunner()


class _FakeInternetAgent:
    instances: ClassVar[list["_FakeInternetAgent"]] = []
    run_result: ClassVar[str] = "fake answer"

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.run_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        type(self).instances.append(self)

    def run(self, *args: Any, **kwargs: Any) -> str:
        self.run_calls.append((args, kwargs))
        return type(self).run_result


class _FakeMultiModelSystem:
    instances: ClassVar[list["_FakeMultiModelSystem"]] = []
    result: ClassVar[Any] = "fake multi result"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_args = args
        self.init_kwargs = kwargs
        self.setup_calls: list[dict[str, Any]] = []
        self.execute_calls: list[dict[str, Any]] = []
        type(self).instances.append(self)

    def setup_use_case_workers(self, *args: Any, **kwargs: Any) -> None:
        self.setup_calls.append({"args": args, "kwargs": kwargs})

    async def execute_multi_model_workflow(self, *args: Any, **kwargs: Any) -> Any:
        self.execute_calls.append({"args": args, "kwargs": kwargs})
        return type(self).result


@pytest.fixture
def fake_internet_agent(monkeypatch: pytest.MonkeyPatch) -> type[_FakeInternetAgent]:
    _FakeInternetAgent.instances = []
    _FakeInternetAgent.run_result = "fake answer"
    monkeypatch.setattr("agentic_internet.cli.InternetAgent", _FakeInternetAgent)
    return _FakeInternetAgent


@pytest.fixture
def fake_multi_system(monkeypatch: pytest.MonkeyPatch) -> type[_FakeMultiModelSystem]:
    _FakeMultiModelSystem.instances = []
    _FakeMultiModelSystem.result = "fake multi result"
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.setattr("agentic_internet.cli.MultiModelSerpAPISystem", _FakeMultiModelSystem)
    return _FakeMultiModelSystem


def _contains_value(value: Any, needle: Any) -> bool:
    """Recursively check whether ``needle`` appears anywhere inside ``value``."""
    if value == needle and type(value) is type(needle):
        return True
    if isinstance(value, dict):
        return any(_contains_value(k, needle) or _contains_value(v, needle) for k, v in value.items())
    if isinstance(value, list | tuple | set):
        return any(_contains_value(item, needle) for item in value)
    return False


class TestRunCommand:
    def test_run_constructs_agent_from_options_and_exits_zero(self, fake_internet_agent):
        result = runner.invoke(cli.app, ["run", "what is new", "--model", "m1", "--quiet", "-i", "5"])

        assert result.exit_code == 0, result.output
        agent = fake_internet_agent.instances[0]
        assert agent.init_kwargs == {"model_id": "m1", "verbose": False, "max_iterations": 5}
        assert agent.run_calls == [(("what is new",), {})]

    def test_run_error_string_still_exits_zero(self, fake_internet_agent):
        fake_internet_agent.run_result = "Error executing task: provider exploded"

        result = runner.invoke(cli.app, ["run", "task", "--quiet"])

        # RTM-characterization: current behavior; expected to change in RTM-5
        # InternetAgent.run() swallows failures into a string, so the CLI reports success.
        assert result.exit_code == 0, result.output

    def test_run_output_writes_result_text(self, fake_internet_agent, tmp_path):
        fake_internet_agent.run_result = "the final answer"
        output = tmp_path / "out.txt"

        result = runner.invoke(cli.app, ["run", "task", "--quiet", "--output", str(output)])

        assert result.exit_code == 0, result.output
        assert output.read_text() == "the final answer"
        assert "Output saved to" in result.output

    def test_run_output_writes_error_string_as_if_successful(self, fake_internet_agent, tmp_path):
        fake_internet_agent.run_result = "Error executing task: boom"
        output = tmp_path / "out.txt"

        result = runner.invoke(cli.app, ["run", "task", "--quiet", "-o", str(output)])

        # RTM-characterization: current behavior; expected to change in RTM-5
        assert result.exit_code == 0, result.output
        assert output.read_text() == "Error executing task: boom"

    def test_run_construction_exception_exits_one(self, monkeypatch):
        def broken_agent(**kwargs: Any) -> None:
            raise RuntimeError("no model")

        monkeypatch.setattr("agentic_internet.cli.InternetAgent", broken_agent)

        result = runner.invoke(cli.app, ["run", "task", "--quiet"])

        assert result.exit_code == 1
        assert "no model" in result.output


class TestResearchCommand:
    def test_invalid_depth_exits_one_before_constructing_agent(self, monkeypatch):
        constructed: list[dict[str, Any]] = []
        monkeypatch.setattr("agentic_internet.cli.ResearchAgent", lambda **kwargs: constructed.append(kwargs))

        result = runner.invoke(cli.app, ["research", "topic", "--depth", "exhaustive"])

        assert result.exit_code == 1
        assert constructed == []


class TestMultiCommand:
    def test_workers_option_is_not_forwarded(self, fake_multi_system):
        result = runner.invoke(cli.app, ["multi", "assess", "--workers", "7", "--quiet"])

        assert result.exit_code == 0, result.output
        system = fake_multi_system.instances[0]
        recorded = {
            "init_args": system.init_args,
            "init_kwargs": system.init_kwargs,
            "setup_calls": system.setup_calls,
            "execute_calls": system.execute_calls,
        }
        # RTM-characterization: current behavior; expected to change in RTM-6
        # --workers/max_workers is declared on the command but never reaches the system.
        assert not _contains_value(recorded, 7)
        assert not _contains_value(recorded, "max_workers")
        assert system.init_kwargs == {"serpapi_key": None, "context_window_size": 16384}

    def test_multi_passes_recipe_timeout_and_use_case(self, fake_multi_system):
        recipe = get_use_case_recipe("market_intelligence")

        result = runner.invoke(cli.app, ["multi", "size the market", "-u", "market_intelligence", "--quiet"])

        assert result.exit_code == 0, result.output
        system = fake_multi_system.instances[0]
        assert system.setup_calls == [
            {
                "args": (),
                "kwargs": {
                    "use_case_id": "market_intelligence",
                    "default_model": None,
                    "worker_model_overrides": {},
                },
            }
        ]
        assert system.execute_calls == [
            {
                "args": ("size the market",),
                "kwargs": {
                    "timeout": recipe.timeout_seconds,
                    "orchestrator_model": recipe.coordinator_model_role,
                    "use_case_id": "market_intelligence",
                },
            }
        ]

    def test_multi_default_use_case_is_research(self, fake_multi_system):
        recipe = get_use_case_recipe("research")

        result = runner.invoke(cli.app, ["multi", "task", "--quiet"])

        assert result.exit_code == 0, result.output
        call = fake_multi_system.instances[0].execute_calls[0]["kwargs"]
        assert call["use_case_id"] == "research"
        assert call["timeout"] == recipe.timeout_seconds

    def test_multi_error_json_result_still_exits_zero(self, fake_multi_system, tmp_path):
        error_payload = json.dumps({"error": "No workers available.", "task": "task"})
        fake_multi_system.result = error_payload
        output = tmp_path / "multi.json"

        result = runner.invoke(cli.app, ["multi", "task", "--quiet", "--output", str(output)])

        # RTM-characterization: current behavior; expected to change in RTM-6
        # An error payload from the system is reported as a successful run.
        assert result.exit_code == 0, result.output
        saved = json.loads(output.read_text())
        assert saved == {
            "task": "task",
            "models": None,
            "use_case": "research",
            "worker_model_overrides": {},
            "results": error_payload,
        }

    def test_multi_unknown_use_case_exits_one(self, fake_multi_system):
        result = runner.invoke(cli.app, ["multi", "task", "-u", "does_not_exist", "--quiet"])

        assert result.exit_code == 1
        assert fake_multi_system.instances == []
