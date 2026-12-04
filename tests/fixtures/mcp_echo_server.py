"""Minimal, offline stdio MCP server used by the local MCP lifecycle tests.

This script is repository-controlled test infrastructure. It only uses the
installed ``mcp`` package (``mcp.server.fastmcp``), performs no network I/O,
and communicates with its parent exclusively over stdin/stdout pipes.
"""

import os

from mcp.server.fastmcp import FastMCP

server = FastMCP(name="agentic-internet-test-echo", log_level="WARNING")


@server.tool()
def echo(text: str) -> str:
    """Return the given text prefixed with ECHO_PREFIX (default "echo: ")."""
    prefix = os.environ.get("ECHO_PREFIX", "echo: ")
    return f"{prefix}{text}"


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def server_pid() -> int:
    """Return the operating-system process id of this server."""
    return os.getpid()


@server.tool()
def env_is_set(name: str) -> bool:
    """Report whether an environment variable is present (never its value)."""
    return name in os.environ


if __name__ == "__main__":
    server.run(transport="stdio")
