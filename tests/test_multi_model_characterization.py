"""Characterization tests for ``MultiModelSerpAPISystem`` (RTM-0).

These pin the multi-model runtime's current behavior, including known defects,
without network access or API keys. SmolAgents agent classes and model lookup
are replaced with fakes; orchestrator runs are kept well under two seconds.

PR #7 (stabilization baseline) split ``multi_model_serpapi`` into the
``agentic_internet.agents.multi_model`` package and left the old module as a
re-export shim. Fakes are therefore patched where names are looked up now:
``multi_model.system`` (``CodeAgent``/``ToolCallingAgent``) and the per-instance
``ModelManager``.
"""

import asyncio
import json
import threading
import time
from typing import Any, ClassVar

import pytest

from agentic_internet.agents.multi_model import system as mm_system
from agentic_internet.agents.multi_model.model_manager import ModelManager
from agentic_internet.agents.multi_model.system import MultiModelSerpAPISystem
from agentic_internet.agents.multi_model.tools import AgentTool
from agentic_internet.agents.use_cases import UseCaseRecipe, WorkerRecipe, get_use_case_recipe


class _FakeModel:
    def __init__(self, model_id: str = "openrouter/openai/gpt-fake") -> None:
        self.model_id = model_id


class _RecordingAgent:
    """Stand-in for a SmolAgents worker agent class."""

    instances: ClassVar[list["_RecordingAgent"]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        type(self).instances.append(self)

    def run(self, task: str) -> str:
        return f"worker:{task}"


@pytest.fixture
def no_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENROUTER_API_KEY", "SERPAPI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def system(no_provider_keys: None, monkeypatch: pytest.MonkeyPatch) -> MultiModelSerpAPISystem:
    instance = MultiModelSerpAPISystem()
    # Keep tool construction hermetic: recipes resolve against an empty inventory.
    monkeypatch.setattr(instance, "create_use_case_tool_inventory", lambda: [])
    return instance


def _tiny_recipe(timeout_seconds: float = 600) -> UseCaseRecipe:
    return UseCaseRecipe(
        id="tiny",
        description="Tiny recipe for characterization tests.",
        coordinator_model_role="orchestrator",
        workers=(WorkerRecipe(name="only_worker", description="Does the work.", model_role="search_researcher"),),
        timeout_seconds=timeout_seconds,
    )


def _prime_for_orchestration(
    system: MultiModelSerpAPISystem,
    monkeypatch: pytest.MonkeyPatch,
    orchestrator_cls: type,
    recipe: UseCaseRecipe,
) -> None:
    """Install one fake worker, a fake orchestrator model, and a fake CodeAgent."""
    # Guard against patching a stale module: CodeAgent must be resolved from mm_system's globals.
    assert MultiModelSerpAPISystem.execute_multi_model_workflow.__globals__ is vars(mm_system)
    system.active_use_case_recipe = recipe
    system.active_use_case_tools = None
    system.workers = {"only_worker": _RecordingAgent()}  # type: ignore[dict-item]
    system.worker_tools = {}
    monkeypatch.setattr(system.model_manager, "get_model_for_role", lambda role: _FakeModel())
    monkeypatch.setattr(mm_system, "CodeAgent", orchestrator_cls)


class TestModelManagerWithoutKeys:
    def test_no_openrouter_key_disables_models(self, no_provider_keys):
        manager = ModelManager()

        assert manager.models_available is False
        assert manager.get_model_for_role("orchestrator") is None
        assert manager.get_model_for_role("claude-opus-4.5") is None
        # Model attributes are never set when the key is missing.
        assert not hasattr(manager, "claude")


class TestExecuteWithoutWorkers:
    def test_no_workers_returns_error_json(self, system):
        payload = json.loads(asyncio.run(system.execute_multi_model_workflow("find things")))

        assert set(payload) == {"error", "task"}
        assert payload["error"] == "No workers available. Please check API keys and configuration."
        assert payload["task"] == "find things"
        # The task context is still replaced before the early return.
        assert system.current_task_context is not None
        assert system.current_task_context.objective == "find things"


class TestTimeout:
    def test_recipe_timeout_message_reports_none(self, system, monkeypatch):
        finished = threading.Event()

        class SlowOrchestrator(_RecordingAgent):
            def run(self, task: str) -> str:
                time.sleep(0.3)  # only slightly longer than the recipe timeout
                finished.set()
                return "too late"

        _prime_for_orchestration(system, monkeypatch, SlowOrchestrator, _tiny_recipe(timeout_seconds=0.05))

        started = time.monotonic()
        payload = json.loads(asyncio.run(system.execute_multi_model_workflow("slow task")))
        elapsed = time.monotonic() - started

        # RTM-characterization: current behavior; expected to change in RTM-6
        # The recipe timeout is enforced (effective_timeout), but the message interpolates the
        # `timeout` argument (None). Still present after PR #7 in multi_model/system.py.
        assert payload == {
            "error": "Multi-model workflow execution exceeded None seconds",
            "task": "slow task",
        }
        # asyncio.run joins the worker thread on shutdown; the thread is not cancelled.
        assert finished.is_set()
        assert elapsed < 2
        last_episode = system.memory.episodic[-1]
        assert last_episode["success"] is False
        assert last_episode["agent"] == "multi_model_orchestrator"

    def test_explicit_timeout_is_reported(self, system, monkeypatch):
        class SlowOrchestrator(_RecordingAgent):
            def run(self, task: str) -> str:
                time.sleep(0.3)
                return "too late"

        _prime_for_orchestration(system, monkeypatch, SlowOrchestrator, _tiny_recipe())

        payload = json.loads(asyncio.run(system.execute_multi_model_workflow("slow task", timeout=0.05)))

        assert payload["error"] == "Multi-model workflow execution exceeded 0.05 seconds"

    def test_orchestrator_receives_recipe_max_steps(self, system, monkeypatch):
        class QuickOrchestrator(_RecordingAgent):
            instances: ClassVar[list[_RecordingAgent]] = []

            def run(self, task: str) -> str:
                return "done"

        recipe = _tiny_recipe()
        _prime_for_orchestration(system, monkeypatch, QuickOrchestrator, recipe)

        payload = json.loads(asyncio.run(system.execute_multi_model_workflow("quick task", timeout=5)))

        assert payload["primary_result"] == "done"
        assert set(payload) == {"primary_result", "use_case", "search_performance", "cross_engine_analysis"}
        orchestrator = QuickOrchestrator.instances[0]
        assert orchestrator.kwargs["max_steps"] == recipe.max_steps


class TestAgentToolFailureAsEvidence:
    def test_worker_exception_becomes_string(self):
        class ExplodingAgent:
            def run(self, task: str) -> str:
                raise RuntimeError("rate limited")

        tool = AgentTool(agent=ExplodingAgent(), agent_name="search_researcher", agent_description="Searches.")

        # RTM-characterization: current behavior; expected to change in RTM-6
        # Worker failures are returned to the orchestrator as ordinary tool output.
        assert tool.forward("look up X") == "Agent search_researcher failed: rate limited"

    def test_missing_worker_becomes_string(self):
        tool = AgentTool(agent=None, agent_name="ghost_worker", agent_description="Missing.")

        assert tool.forward("anything") == "Agent ghost_worker is not available"

    def test_success_is_stringified(self):
        tool = AgentTool(agent=_RecordingAgent(), agent_name="echo_worker", agent_description="Echoes.")

        assert tool.forward("hello") == "worker:hello"


class TestSetupUseCaseWorkers:
    def test_worker_without_model_is_silently_skipped(self, system, monkeypatch):
        recipe = get_use_case_recipe("research")
        missing = "ecommerce_analyst"
        missing_worker = next(worker for worker in recipe.workers if worker.name == missing)
        assert missing_worker.required is True

        monkeypatch.setattr(
            system.model_manager,
            "get_model_for_role",
            lambda role: None if role == missing_worker.model_role else _FakeModel(),
        )
        monkeypatch.setattr(mm_system, "ToolCallingAgent", _RecordingAgent)
        monkeypatch.setattr(mm_system, "CodeAgent", _RecordingAgent)

        # RTM-characterization: current behavior; expected to change in RTM-6
        # required=True is not enforced: no exception, the worker is just absent.
        returned = system.setup_use_case_workers("research")

        assert returned is recipe
        assert missing not in system.workers
        assert missing not in system.worker_tools
        assert set(system.workers) == set(recipe.worker_names()) - {missing}
        # The fakes were actually applied (no real SmolAgents agent was built).
        assert all(isinstance(worker, _RecordingAgent) for worker in system.workers.values())

    def test_no_models_at_all_yields_empty_workers(self, system):
        recipe = system.setup_use_case_workers("research")

        assert recipe.id == "research"
        assert system.workers == {}
        assert system.worker_tools == {}


class TestSharedRunState:
    def test_overlapping_runs_share_single_task_context(self, system, monkeypatch):
        observed: list[str] = []

        class ObservingOrchestrator(_RecordingAgent):
            def run(self, task: str) -> str:
                time.sleep(0.1)
                context = system.current_task_context
                observed.append(context.objective if context else "<none>")
                return f"done:{task}"

        _prime_for_orchestration(system, monkeypatch, ObservingOrchestrator, _tiny_recipe())

        async def run_both() -> list[str]:
            return await asyncio.gather(
                system.execute_multi_model_workflow("task-A", timeout=5),
                system.execute_multi_model_workflow("task-B", timeout=5),
            )

        results = [json.loads(raw) for raw in asyncio.run(run_both())]

        assert [r["primary_result"] for r in results] == ["done:task-A", "done:task-B"]
        # RTM-characterization: current behavior; expected to change in RTM-6
        # One mutable current_task_context per system: the second run overwrites the first,
        # so the first run observes the second run's objective. Still present after PR #7.
        assert observed == ["task-B", "task-B"]
        assert system.current_task_context is not None
        assert system.current_task_context.objective == "task-B"

    def test_sequential_runs_replace_task_context(self, system):
        asyncio.run(system.execute_multi_model_workflow("first"))
        first_context = system.current_task_context

        asyncio.run(system.execute_multi_model_workflow("second"))

        assert system.current_task_context is not first_context
        assert system.current_task_context is not None
        assert system.current_task_context.objective == "second"
