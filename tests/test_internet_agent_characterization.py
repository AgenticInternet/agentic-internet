"""Characterization tests for ``InternetAgent`` and ``ResearchAgent`` (RTM-0).

These tests pin what the code does TODAY, including known defects, so later
runtime refactors (RTM-1..RTM-8) can prove they preserve or intentionally change
behavior. They use fakes only: no live providers, network, or API keys.

Where a test pins a known defect it carries a comment of the form
``# RTM-characterization: current behavior; expected to change in RTM-<n>``.
"""

from datetime import datetime
from typing import Any, ClassVar

import pytest

from agentic_internet.agents import internet_agent as internet_agent_module
from agentic_internet.agents.internet_agent import InternetAgent, ResearchAgent
from agentic_internet.exceptions import ModelInitializationError


class _RecordingAgentClass:
    """Stand-in for a SmolAgents agent class that records constructor kwargs."""

    instances: ClassVar[list["_RecordingAgentClass"]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        type(self).instances.append(self)


class _RecordingToolCallingAgent(_RecordingAgentClass):
    instances: ClassVar[list["_RecordingAgentClass"]] = []


class _RecordingCodeAgent(_RecordingAgentClass):
    instances: ClassVar[list["_RecordingAgentClass"]] = []


class _FakeTool:
    name = "fake_tool"
    description = "A fake tool used only for characterization tests."


class _FakeInnerAgent:
    """Fake SmolAgents agent exposing ``run`` and recording every call."""

    def __init__(self, result: Any = "fake result", error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run(self, task: str, **kwargs: Any) -> Any:
        self.calls.append((task, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def patched_agent_classes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace model initialization and SmolAgents classes with recorders."""
    _RecordingToolCallingAgent.instances = []
    _RecordingCodeAgent.instances = []
    fake_model = object()
    monkeypatch.setattr(internet_agent_module, "initialize_model", lambda model_id, verbose=True: fake_model)
    monkeypatch.setattr(internet_agent_module, "ToolCallingAgent", _RecordingToolCallingAgent)
    monkeypatch.setattr(internet_agent_module, "CodeAgent", _RecordingCodeAgent)
    return {"tool_calling": _RecordingToolCallingAgent, "code": _RecordingCodeAgent, "model": fake_model}


def _bare_agent(inner: _FakeInnerAgent, cls: type[InternetAgent] = InternetAgent) -> InternetAgent:
    """Build an agent without running ``__init__`` (no model, no tools)."""
    agent = cls.__new__(cls)
    agent.verbose = False
    agent.agent = inner
    return agent


class TestAgentConstruction:
    def test_default_agent_type_is_tool_calling(self, patched_agent_classes):
        agent = InternetAgent(tools=[_FakeTool()], verbose=False)

        assert agent.agent_type == "tool_calling"
        assert isinstance(agent.agent, _RecordingToolCallingAgent)
        assert _RecordingCodeAgent.instances == []

    # The max_steps/planning_interval values (including planning_enabled=False -> None) and the
    # ``tools=[]`` handling are covered by upstream tests/test_internet_agent.py. The tests below
    # add the exact constructor contract (no other kwargs, identity of tools/model, imports).

    def test_tool_calling_agent_receives_exact_controls(self, patched_agent_classes):
        tools = [_FakeTool()]
        agent = InternetAgent(tools=tools, verbose=False, max_iterations=3, planning_enabled=True)

        recorded = agent.agent
        assert isinstance(recorded, _RecordingToolCallingAgent)
        # Fixed upstream in PR #7 (stabilization baseline): max_iterations and planning_enabled
        # are now forwarded to ToolCallingAgent as max_steps and planning_interval.
        assert recorded.kwargs == {
            "tools": tools,
            "model": patched_agent_classes["model"],
            "max_steps": 3,
            "planning_interval": 1,
        }
        assert recorded.kwargs["tools"] is tools
        assert recorded.kwargs["model"] is patched_agent_classes["model"]
        assert recorded.args == ()

    def test_code_agent_receives_exact_controls_and_imports(self, patched_agent_classes):
        agent = InternetAgent(
            tools=[_FakeTool()],
            verbose=False,
            max_iterations=4,
            planning_enabled=True,
            agent_type="code",
            additional_authorized_imports=["bs4"],
        )

        recorded = agent.agent
        assert isinstance(recorded, _RecordingCodeAgent)
        assert _RecordingToolCallingAgent.instances == []
        # Fixed upstream in PR #7 (stabilization baseline): planning_enabled now becomes
        # planning_interval for CodeAgent as well.
        assert set(recorded.kwargs) == {
            "tools",
            "model",
            "max_steps",
            "planning_interval",
            "additional_authorized_imports",
        }
        assert recorded.kwargs["max_steps"] == 4
        assert recorded.kwargs["planning_interval"] == 1
        imports = recorded.kwargs["additional_authorized_imports"]
        assert imports[-1] == "bs4"
        assert {"pandas", "numpy", "json", "requests", "math"} <= set(imports)

    def test_tools_none_loads_default_tools(self, patched_agent_classes, monkeypatch):
        sentinel_tools = [_FakeTool()]
        monkeypatch.setattr(InternetAgent, "_get_default_tools", lambda self: sentinel_tools)

        agent = InternetAgent(tools=None, verbose=False)

        # Fixed upstream in PR #7 (stabilization baseline): only ``tools=None`` loads defaults;
        # an explicit ``tools=[]`` is honored (asserted in upstream tests/test_internet_agent.py).
        assert agent.tools is sentinel_tools
        assert agent.agent.kwargs["tools"] is sentinel_tools

    def test_missing_model_raises_model_initialization_error(self, monkeypatch):
        monkeypatch.setattr(internet_agent_module, "initialize_model", lambda model_id, verbose=True: None)

        with pytest.raises(ModelInitializationError):
            InternetAgent(model_id="no-such-model", tools=[_FakeTool()], verbose=False)


class TestRun:
    def test_success_returns_str_of_result(self):
        inner = _FakeInnerAgent(result=42)
        agent = _bare_agent(inner)

        assert agent.run("compute") == "42"
        assert inner.calls == [("compute", {})]

    def test_extra_kwargs_are_forwarded_to_inner_agent(self):
        inner = _FakeInnerAgent(result="ok")
        agent = _bare_agent(inner)

        assert agent.run("task", show_result=False, reset=False) == "ok"
        # show_result is consumed by InternetAgent.run; everything else passes through.
        assert inner.calls == [("task", {"reset": False})]

    def test_exception_is_returned_as_error_string_not_raised(self):
        inner = _FakeInnerAgent(error=RuntimeError("provider exploded"))
        agent = _bare_agent(inner)

        # RTM-characterization: current behavior; expected to change in RTM-5
        # Failures are flattened into a success-shaped string instead of a typed failed result.
        result = agent.run("task")

        assert result == "Error executing task: provider exploded"
        assert isinstance(result, str)


class TestResearchAgent:
    def _research_agent(self, inner: _FakeInnerAgent) -> ResearchAgent:
        agent = _bare_agent(inner, ResearchAgent)
        assert isinstance(agent, ResearchAgent)
        agent.research_history = []
        return agent

    def test_research_returns_expected_shape(self):
        inner = _FakeInnerAgent(result="findings text")
        agent = self._research_agent(inner)

        entry = agent.research("quantum batteries", depth="quick")

        assert set(entry) == {"topic", "depth", "findings", "timestamp"}
        assert entry["topic"] == "quantum batteries"
        assert entry["depth"] == "quick"
        assert entry["findings"] == "findings text"
        datetime.fromisoformat(entry["timestamp"])
        assert inner.calls == [
            (
                "Quickly search for basic information about quantum batteries. Provide a brief summary.",
                {},
            )
        ]
        assert agent.get_research_history() == [entry]

    def test_unknown_depth_falls_back_to_moderate_prompt(self):
        inner = _FakeInnerAgent(result="r")
        agent = self._research_agent(inner)

        entry = agent.research("solid state", depth="exhaustive")

        moderate_prompt = (
            "Research solid state. Search for information, find recent news, "
            "and provide a comprehensive summary with sources."
        )
        assert inner.calls == [(moderate_prompt, {})]
        # The unrecognized depth is still recorded verbatim.
        assert entry["depth"] == "exhaustive"

    def test_research_error_is_stored_as_findings(self):
        inner = _FakeInnerAgent(error=ValueError("no search"))
        agent = self._research_agent(inner)

        # RTM-characterization: current behavior; expected to change in RTM-5
        entry = agent.research("topic")

        assert entry["findings"] == "Error executing task: no search"
        assert agent.get_research_history() == [entry]


class TestChat:
    def test_each_turn_calls_run_without_reset_false(self, monkeypatch):
        inner = _FakeInnerAgent(result="reply")
        agent = _bare_agent(inner)
        agent.tools = [_FakeTool()]
        inputs = iter(["hello", "tell me more", "exit"])
        monkeypatch.setattr(internet_agent_module.console, "input", lambda prompt="": next(inputs))

        agent.chat()

        # RTM-characterization: current behavior; expected to change in RTM-5
        # Turns are stateless: no reset=False is passed, so SmolAgents resets memory every turn
        # and the local chat_history list is never fed back to the model.
        assert inner.calls == [("hello", {}), ("tell me more", {})]

    def test_chat_turns_go_through_internet_agent_run(self, monkeypatch):
        agent = _bare_agent(_FakeInnerAgent())
        run_calls: list[str] = []

        def fake_run(task: str, **kwargs: Any) -> str:
            run_calls.append(task)
            return "ok"

        agent.run = fake_run  # type: ignore[method-assign]
        inputs = iter(["first", "help", "quit"])
        monkeypatch.setattr(internet_agent_module.console, "input", lambda prompt="": next(inputs))

        agent.chat()

        # "help" is handled locally; only real prompts reach run().
        assert run_calls == ["first"]

    def test_chat_ends_on_keyboard_interrupt(self, monkeypatch):
        inner = _FakeInnerAgent()
        agent = _bare_agent(inner)

        def interrupt(prompt: str = "") -> str:
            raise KeyboardInterrupt

        monkeypatch.setattr(internet_agent_module.console, "input", interrupt)

        agent.chat()

        assert inner.calls == []
