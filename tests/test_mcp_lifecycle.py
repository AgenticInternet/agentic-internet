"""Real local MCP process-lifecycle tests (stdio transport, offline).

These tests start ``tests/fixtures/mcp_echo_server.py`` as a subprocess through
the project's own MCP integration, list its tools, call them end to end, and
verify that the server process is gone after the context manager exits.

``trust_remote_code=True`` is set explicitly because SmolAgents refuses to load
MCP tools without it. That is safe here: the server is a local,
repository-controlled fixture that performs no network I/O. Stdio MCP uses
pipes only, so the default-lane socket guard stays active during these tests.
"""

import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from agentic_internet.tools.mcp_integration import (
    MCPServerManager,
    MCPToolIntegration,
    is_mcp_available,
    mcp_tools,
)

SERVER_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_echo_server.py"
EXPECTED_TOOLS = {"echo", "add", "server_pid", "env_is_set"}
#: Hard per-test deadline for the whole start/list/call/shutdown cycle.
LIFECYCLE_TIMEOUT_S = 20.0
#: How long to wait for the server process to disappear after shutdown.
EXIT_TIMEOUT_S = 5.0

pytestmark = [
    pytest.mark.skipif(not is_mcp_available(), reason="mcp/smolagents MCP support not installed"),
    pytest.mark.skipif(sys.platform == "win32", reason="process liveness checks use POSIX signals"),
]


@contextmanager
def _deadline(seconds: float) -> Iterator[None]:
    """Raise TimeoutError in the main thread if the block runs longer than ``seconds``."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_timeout(signum, frame):
        raise TimeoutError(f"MCP lifecycle exceeded {seconds}s")

    previous = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # PID now belongs to another user's process: our server is gone.
        return False
    return True


def _wait_for_exit(pid: int, timeout: float = EXIT_TIMEOUT_S) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_alive(pid):
            return True
        time.sleep(0.05)
    return not _is_alive(pid)


@pytest.fixture
def server_pids() -> Iterator[list[int]]:
    """Collect spawned server PIDs and SIGKILL any survivor during teardown."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        if not _wait_for_exit(pid, timeout=1.0):
            os.kill(pid, signal.SIGKILL)


def _tools_by_name(tools) -> dict:
    return {tool.name: tool for tool in tools}


def _stdio_config() -> dict[str, str]:
    # Use this interpreter so the subprocess sees the same installed ``mcp``.
    return {"path": str(SERVER_SCRIPT), "command": sys.executable}


def test_fixture_server_script_exists():
    assert SERVER_SCRIPT.is_file()


def test_stdio_server_full_lifecycle(server_pids):
    started = time.monotonic()
    with (
        _deadline(LIFECYCLE_TIMEOUT_S),
        MCPToolIntegration.connect(
            _stdio_config(),
            transport_type="stdio",
            env={"ECHO_PREFIX": "fixture> "},
            trust_remote_code=True,
        ) as tools,
    ):
        # The default-lane network guard is active while the server runs.
        assert getattr(socket.socket.connect, "__hermetic_guard__", False)

        by_name = _tools_by_name(tools)
        assert set(by_name) == EXPECTED_TOOLS

        pid = int(by_name["server_pid"]())
        server_pids.append(pid)
        assert pid != os.getpid()
        assert _is_alive(pid)

        assert by_name["echo"](text="hello") == "fixture> hello"
        assert str(by_name["add"](a=2, b=3)) == "5"
        # Custom env reaches the server; isolated provider keys do not.
        assert str(by_name["env_is_set"](name="ECHO_PREFIX")).lower() == "true"
        assert str(by_name["env_is_set"](name="OPENAI_API_KEY")).lower() == "false"

    assert _wait_for_exit(pid), f"MCP server process {pid} still running after shutdown"
    assert time.monotonic() - started < LIFECYCLE_TIMEOUT_S


def test_mcp_tools_convenience_wrapper(server_pids, monkeypatch):
    # ``mcp_tools(server_path=...)`` launches plain ``python``; make sure that
    # resolves to this interpreter (which has ``mcp`` installed).
    monkeypatch.setenv("PATH", os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))

    with (
        _deadline(LIFECYCLE_TIMEOUT_S),
        mcp_tools(server_path=str(SERVER_SCRIPT), trust_remote_code=True) as tools,
    ):
        by_name = _tools_by_name(tools)
        assert set(by_name) == EXPECTED_TOOLS
        pid = int(by_name["server_pid"]())
        server_pids.append(pid)
        assert by_name["echo"](text="ping") == "echo: ping"

    assert _wait_for_exit(pid), f"MCP server process {pid} still running after shutdown"


def test_server_manager_connect_all_single_server(server_pids):
    manager = MCPServerManager()
    manager.add_server("echo", _stdio_config(), trust_remote_code=True)

    with _deadline(LIFECYCLE_TIMEOUT_S), manager.connect_all() as tools:
        by_name = _tools_by_name(tools)
        assert set(by_name) == EXPECTED_TOOLS
        pid = int(by_name["server_pid"]())
        server_pids.append(pid)

    assert _wait_for_exit(pid), f"MCP server process {pid} still running after shutdown"


def test_untrusted_server_is_refused():
    with (
        _deadline(LIFECYCLE_TIMEOUT_S),
        pytest.raises(ValueError, match="trust_remote_code"),
        MCPToolIntegration.connect(_stdio_config(), trust_remote_code=False),
    ):
        pytest.fail("tools must not load without trust_remote_code=True")
