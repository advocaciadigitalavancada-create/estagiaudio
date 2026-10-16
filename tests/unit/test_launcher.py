"""
tests.unit.test_launcher
~~~~~~~~~~~~~~~~~~~~~~~~
Unit test suite for desktop launcher (app.py) server configuration,
browser launcher thread, banner display, and shutdown handling.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from app import get_server_config, main, open_browser_delayed, print_banner


class TestLauncherConfig:
    """Tests for desktop launcher host, port, and environment variables."""

    def test_default_server_config(self, monkeypatch):
        monkeypatch.delenv("ESTAGIAUDIO_HOST", raising=False)
        monkeypatch.delenv("ESTAGIAUDIO_PORT", raising=False)
        host, port = get_server_config()
        assert host == "127.0.0.1"
        assert port == 8000

    def test_custom_port_environment_variable(self, monkeypatch):
        monkeypatch.setenv("ESTAGIAUDIO_PORT", "8888")
        host, port = get_server_config()
        assert port == 8888

    def test_custom_host_environment_variable(self, monkeypatch):
        monkeypatch.setenv("ESTAGIAUDIO_HOST", "0.0.0.0")
        host, port = get_server_config()
        assert host == "0.0.0.0"

    def test_invalid_port_fallback_to_default(self, monkeypatch):
        monkeypatch.setenv("ESTAGIAUDIO_PORT", "not_a_valid_number")
        host, port = get_server_config()
        assert port == 8000


class TestLauncherBrowserOpener:
    """Tests for browser launch helper and banner output."""

    @patch("webbrowser.open")
    def test_open_browser_delayed_success(self, mock_webbrowser):
        open_browser_delayed("http://127.0.0.1:8000", delay=0.01)
        mock_webbrowser.assert_called_once_with("http://127.0.0.1:8000")

    @patch("webbrowser.open", side_effect=Exception("No browser installed"))
    def test_open_browser_delayed_handles_exception_gracefully(self, mock_webbrowser):
        # Should not raise exception
        open_browser_delayed("http://127.0.0.1:8000", delay=0.01)

    def test_print_banner_output(self, capsys):
        print_banner("127.0.0.1", 8000)
        captured = capsys.readouterr()
        assert "ESTAGIAÚDIO" in captured.out
        assert "100% Offline" in captured.out
        assert "http://127.0.0.1:8000" in captured.out


class TestLauncherMain:
    """Tests for main() execution handling."""

    @patch("uvicorn.run", side_effect=KeyboardInterrupt)
    @patch("threading.Thread")
    def test_main_keyboard_interrupt_graceful_exit(self, mock_thread, mock_uvicorn):
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
