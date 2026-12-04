"""Tests for the hermetic fixtures defined in tests/conftest.py."""

import importlib
import os
import socket
import tempfile
from pathlib import Path

import dotenv
import dotenv.main
import pytest

from tests.conftest import (
    BLOCKED_NETWORK_MESSAGE,
    IMPORT_CACHE_DIR,
    PACKAGE_IMPORTED_BEFORE_CONFTEST,
    PROVIDER_ENV_VARS,
    is_isolated_env_var,
)

SETTINGS_MODULE = importlib.import_module("agentic_internet.config.settings")


def _listening_socket(family: int, host: str) -> socket.socket:
    server = socket.socket(family, socket.SOCK_STREAM)
    server.bind((host, 0))
    server.listen(8)
    server.settimeout(2)
    return server


def _accept_and_close(server: socket.socket) -> None:
    """Drain one queued connection so the listen backlog never overflows.

    On macOS a full accept queue answers new SYNs with RST, so unaccepted
    connections against a tiny backlog fail at random with ECONNRESET (errno 54).
    """
    conn, _ = server.accept()
    conn.close()


class TestEnvironmentIsolation:
    def test_conftest_ran_before_package_import(self):
        assert PACKAGE_IMPORTED_BEFORE_CONFTEST is False

    @pytest.mark.parametrize("name", PROVIDER_ENV_VARS)
    def test_provider_env_vars_absent(self, name):
        assert name not in os.environ

    def test_no_mcp_env_vars(self):
        assert [key for key in os.environ if key.startswith("MCP_")] == []

    def test_shared_settings_have_no_provider_keys(self):
        shared = SETTINGS_MODULE.settings
        for attr in (
            "openai_api_key",
            "anthropic_api_key",
            "openrouter_api_key",
            "huggingface_token",
            "browser_use_api_key",
            "exa_api_key",
        ):
            assert getattr(shared, attr) is None, attr

    def test_isolated_env_var_matcher(self):
        assert is_isolated_env_var("OPENAI_API_KEY")
        assert is_isolated_env_var("MCP_SERVER_1_TYPE")
        assert not is_isolated_env_var("PATH")

    def test_leaked_var_is_cleared_for_next_test_part1(self):
        # Simulate a badly behaved test that leaks a credential (dummy value).
        os.environ["OPENAI_API_KEY"] = "dummy-leaked-value"

    def test_leaked_var_is_cleared_for_next_test_part2(self):
        assert "OPENAI_API_KEY" not in os.environ


class TestDotenvDisabled:
    def test_load_dotenv_is_noop(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("HERMETIC_DOTENV_PROBE=loaded\nOPENAI_API_KEY=dummy-from-dotenv\n")
        monkeypatch.chdir(tmp_path)

        assert dotenv.load_dotenv() is False
        assert dotenv.load_dotenv(env_file) is False
        assert dotenv.main.load_dotenv(env_file, override=True) is False
        assert "HERMETIC_DOTENV_PROBE" not in os.environ
        assert "OPENAI_API_KEY" not in os.environ

    def test_package_modules_bound_noop_loader(self):
        assert getattr(SETTINGS_MODULE.load_dotenv, "__hermetic_guard__", False) is True

    def test_multi_model_system_bound_noop_loader(self):
        # Since PR #7 the multi_model_serpapi shim no longer calls load_dotenv; the
        # module-level call moved to agentic_internet.agents.multi_model.system.
        module = importlib.import_module("agentic_internet.agents.multi_model.system")
        assert getattr(module.load_dotenv, "__hermetic_guard__", False) is True


class TestCacheDirIsolation:
    def test_import_time_settings_cache_dir_is_temporary(self):
        real_cache = Path.home() / ".cache" / "agentic_internet"
        assert real_cache != IMPORT_CACHE_DIR
        assert Path(tempfile.gettempdir()).resolve() in IMPORT_CACHE_DIR.resolve().parents

    def test_path_home_restored_after_import(self):
        assert Path.home() == Path(os.path.expanduser("~"))


class TestNetworkGuard:
    def test_non_loopback_connect_blocked(self):
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
            pytest.raises(RuntimeError, match=BLOCKED_NETWORK_MESSAGE),
        ):
            sock.connect(("203.0.113.10", 80))  # TEST-NET-3, never routed

    def test_non_loopback_connect_ex_blocked(self):
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
            pytest.raises(RuntimeError, match=BLOCKED_NETWORK_MESSAGE),
        ):
            sock.connect_ex(("203.0.113.10", 80))

    def test_create_connection_blocked_before_dns(self):
        with pytest.raises(RuntimeError, match=BLOCKED_NETWORK_MESSAGE):
            socket.create_connection(("example.com", 443), timeout=1)

    def test_getaddrinfo_blocked_for_remote_host(self):
        with pytest.raises(RuntimeError, match=BLOCKED_NETWORK_MESSAGE):
            socket.getaddrinfo("example.com", 443)

    def test_hostname_connect_blocked(self):
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
            pytest.raises(RuntimeError, match=BLOCKED_NETWORK_MESSAGE),
        ):
            sock.connect(("example.com", 80))

    def test_ipv4_loopback_allowed(self):
        with _listening_socket(socket.AF_INET, "127.0.0.1") as server:
            port = server.getsockname()[1]
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.connect(("127.0.0.1", port))
                _accept_and_close(server)
            with socket.create_connection(("localhost", port), timeout=2):
                _accept_and_close(server)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                assert client.connect_ex(("127.0.0.1", port)) == 0
                _accept_and_close(server)

    @pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 not available")
    def test_ipv6_loopback_allowed(self):
        try:
            server = _listening_socket(socket.AF_INET6, "::1")
        except OSError:
            pytest.skip("IPv6 loopback not configured")
        with server:
            port = server.getsockname()[1]
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as client:
                client.connect(("::1", port))

    @pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not available")
    def test_unix_socket_allowed(self):
        # Short name: AF_UNIX paths are limited to ~104 bytes on macOS.
        directory = tempfile.mkdtemp(prefix="ai-sock-")
        path = os.path.join(directory, "s")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(path)
                server.listen(1)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(path)
        finally:
            if os.path.exists(path):
                os.unlink(path)
            os.rmdir(directory)

    @pytest.mark.integration
    def test_integration_tests_are_exempt(self):
        # No connection is attempted; only verify the guard is not installed.
        for func in (socket.socket.connect, socket.create_connection, socket.getaddrinfo):
            assert not getattr(func, "__hermetic_guard__", False)


class TestFreshSettings:
    def test_fresh_settings_replaces_shared_instances(self, fresh_settings, tmp_path):
        model_utils = importlib.import_module("agentic_internet.utils.model_utils")
        internet_agent = importlib.import_module("agentic_internet.agents.internet_agent")
        config_package = importlib.import_module("agentic_internet.config")

        assert SETTINGS_MODULE.settings is fresh_settings
        assert model_utils.settings is fresh_settings
        assert internet_agent.settings is fresh_settings
        assert config_package.settings is fresh_settings
        assert fresh_settings.cache_dir.is_dir()
        assert tmp_path in fresh_settings.cache_dir.parents

    def test_fresh_settings_reads_monkeypatched_env(self, monkeypatch, request):
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-test-key")
        fresh = request.getfixturevalue("fresh_settings")
        assert fresh.openrouter_api_key == "dummy-test-key"
        assert fresh.get_model_provider("openrouter/anthropic/claude-opus-4.8") == "openrouter"

    def test_shared_settings_restored_after_fresh_settings(self):
        model_utils = importlib.import_module("agentic_internet.utils.model_utils")
        assert model_utils.settings is SETTINGS_MODULE.settings
        assert SETTINGS_MODULE.settings.cache_dir == IMPORT_CACHE_DIR
