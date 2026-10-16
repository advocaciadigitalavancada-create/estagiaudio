#!/usr/bin/env python3
"""
app.py — Desktop Launcher for Estagiaúdio.
Starts the local FastAPI ASGI web server via Uvicorn on 127.0.0.1:8000
and automatically opens the default web browser for immediate use.
100% offline, zero internet telemetry or external calls.
"""

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def get_server_config():
    """Retrieves server host and port configuration from environment or defaults."""
    host = os.environ.get("ESTAGIAUDIO_HOST", DEFAULT_HOST)
    try:
        port = int(os.environ.get("ESTAGIAUDIO_PORT", DEFAULT_PORT))
        if not (1 <= port <= 65535):
            port = DEFAULT_PORT
    except (ValueError, TypeError):
        port = DEFAULT_PORT
    return host, port


def open_browser_delayed(url: str, delay: float = 1.2):
    """Opens the local web application in the system default browser after server boot."""
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception as exc:
        print(f"Não foi possível abrir o navegador automaticamente: {exc}")
        print(f"Acesse manualmente: {url}")


def print_banner(host: str, port: int):
    """Displays startup banner with local server details."""
    scheme = "http"
    url = f"{scheme}://{host}:{port}"
    print("=" * 72)
    print(" ESTAGIAÚDIO — Servidor Local 100% Offline")
    print(" Transcrição, Diarização & Minutagem de Áudio/Vídeo")
    print("=" * 72)
    print(f" Interface Web disponível em: {url}")
    print(" Pressione Ctrl+C a qualquer momento para encerrar.")
    print("=" * 72)


def main():
    """Main launcher entrypoint."""
    host, port = get_server_config()
    scheme = "http"
    target_url = f"{scheme}://{host}:{port}"

    print_banner(host, port)

    # Spawn browser launcher in background thread
    opener_thread = threading.Thread(
        target=open_browser_delayed,
        args=(target_url, 1.2),
        daemon=True,
    )
    opener_thread.start()

    # Start Uvicorn ASGI Server
    try:
        import uvicorn
        uvicorn.run(
            "estagiaudio.web.app:app",
            host=host,
            port=port,
            log_level="info",
            access_log=True,
        )
    except KeyboardInterrupt:
        print("\n\nEncerrando o servidor Estagiaúdio com segurança... Até logo!")
        sys.exit(0)
    except Exception as exc:
        print(f"\nErro ao iniciar servidor local: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
