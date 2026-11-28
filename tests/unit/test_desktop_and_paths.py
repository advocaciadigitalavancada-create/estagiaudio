"""
tests.unit.test_desktop_and_paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for estagiaudio.paths, estagiaudio.desktop (watcher, drop_handler,
launcher, shortcuts), and compatibility shims at the repository root.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import app as root_app
import criar_atalhos as root_shortcuts
import drop_handler as root_drop_handler
import estagiaudio.paths as paths
import watcher as root_watcher
from estagiaudio.desktop.drop_handler import main as drop_main
from estagiaudio.desktop.watcher import acquire_single_instance_lock, run_watcher, wait_for_file_ready


class TestPathsModule:
    def test_project_root_resolves_to_repo_root(self):
        assert (paths.PROJECT_ROOT / "main.py").is_file()
        assert (paths.PROJECT_ROOT / "estagiaudio").is_dir()
        assert paths.AUDIOS_DIR == paths.PROJECT_ROOT / "audios"
        assert paths.OUTPUT_DIR == paths.PROJECT_ROOT / "output"
        assert paths.LOCK_FILE == paths.PROJECT_ROOT / ".watcher.lock"
        assert paths.ICON_PATH == paths.PROJECT_ROOT / "estagiaudio.ico"
        assert paths.WATCHER_PY == paths.PROJECT_ROOT / "watcher.py"
        assert paths.DROP_HANDLER_PY == paths.PROJECT_ROOT / "drop_handler.py"


class TestRootShims:
    def test_root_entrypoints_reexport_expected_symbols(self):
        for sym in ("get_server_config", "open_browser_delayed", "print_banner", "main"):
            assert hasattr(root_app, sym)
        for sym in ("run_watcher", "acquire_single_instance_lock", "wait_for_file_ready", "LOCK_FILE"):
            assert hasattr(root_watcher, sym)
        assert hasattr(root_drop_handler, "main")
        for sym in ("create_shortcut", "get_desktop_paths", "get_startup_path", "main"):
            assert hasattr(root_shortcuts, sym)


class TestDesktopWatcher:
    def test_acquire_lock_blocks_when_active_other_pid(self, tmp_path: Path):
        lock = tmp_path / ".watcher.lock"
        lock.write_text("999999", encoding="utf-8")

        with patch("estagiaudio.desktop.watcher.is_pid_running", return_value=True):
            assert acquire_single_instance_lock(lock_file=lock) is False

    def test_acquire_lock_writes_current_pid_when_free(self, tmp_path: Path):
        lock = tmp_path / ".watcher.lock"
        assert acquire_single_instance_lock(lock_file=lock) is True
        assert lock.read_text(encoding="utf-8").strip() == str(os.getpid())

    def test_wait_for_file_ready_detects_stable_nonempty_file(self, tmp_path: Path):
        f = tmp_path / "sample.wav"
        f.write_bytes(b"RIFF" + b"\x00" * 40)
        assert wait_for_file_ready(f, timeout=2.0, check_interval=0.05) is True

    def test_run_watcher_moves_processed_and_failed_files(self, tmp_path: Path):
        watch_dir = tmp_path / "audios"
        out_dir = tmp_path / "output"
        lock = tmp_path / ".watcher.lock"
        watch_dir.mkdir()

        ok_file = watch_dir / "good.wav"
        ok_file.write_bytes(b"RIFF" + b"\x00" * 40)
        bad_file = watch_dir / "bad.wav"
        bad_file.write_bytes(b"RIFF" + b"\x00" * 40)

        def fake_process(**kwargs):
            return kwargs["file_path"].name == "good.wav"

        with patch("estagiaudio.desktop.watcher.process_and_export_file", side_effect=fake_process), \
             patch("estagiaudio.desktop.watcher.notify_windows"):
            # 4 iterations: good.wav moves on iter 1; bad.wav fails 3 times and moves to erros/ on iter 4
            run_watcher(
                model_size="tiny",
                device="cpu",
                watch_dir=watch_dir,
                output_dir=out_dir,
                lock_file=lock,
                max_iterations=4,
                poll_interval=0.01,
            )

        assert (watch_dir / "concluidos" / "good.wav").exists()
        assert (watch_dir / "erros" / "bad.wav").exists()
        assert not ok_file.exists()
        assert not bad_file.exists()


class TestDesktopDropHandler:
    def test_drop_handler_invokes_main_py_for_each_file(self, tmp_path: Path):
        f1 = tmp_path / "a.wav"
        f2 = tmp_path / "b.wav"
        f1.write_bytes(b"a")
        f2.write_bytes(b"b")
        out_dir = tmp_path / "out"

        with patch("estagiaudio.desktop.drop_handler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            rc = drop_main(
                argv=[str(f1), str(f2)],
                output_dir=out_dir,
                wait_for_exit=False,
                open_output_folder=False,
            )

        assert rc == 0
        assert mock_run.call_count == 2
        cmd_first = mock_run.call_args_list[0].args[0]
        assert str(paths.MAIN_PY) in cmd_first
        assert str(f1) in cmd_first
