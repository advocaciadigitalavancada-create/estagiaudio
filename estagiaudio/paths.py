"""
estagiaudio.paths
~~~~~~~~~~~~~~~~~
Canonical repository and runtime paths anchored to the project root.
Ensures modules moved inside subpackages (e.g. estagiaudio.desktop) always
resolve root directories ('audios/', 'output/', '.watcher.lock', etc.) accurately.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

AUDIOS_DIR: Path = PROJECT_ROOT / "audios"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
DONE_DIR: Path = AUDIOS_DIR / "concluidos"
ERROR_DIR: Path = AUDIOS_DIR / "erros"
LOCK_FILE: Path = PROJECT_ROOT / ".watcher.lock"
ICON_PATH: Path = PROJECT_ROOT / "estagiaudio.ico"

MAIN_PY: Path = PROJECT_ROOT / "main.py"
APP_PY: Path = PROJECT_ROOT / "app.py"
WATCHER_PY: Path = PROJECT_ROOT / "watcher.py"
DROP_HANDLER_PY: Path = PROJECT_ROOT / "drop_handler.py"
BAT_DRAGDROP: Path = PROJECT_ROOT / "transcrever_arraste_aqui.bat"
