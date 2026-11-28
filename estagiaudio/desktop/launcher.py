"""
estagiaudio.desktop.launcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Desktop launcher for Estagiaúdio: starts Uvicorn on 127.0.0.1:8000
and opens the local web interface in the default browser.
"""

import os
import sys
import threading
import time
import webbrowser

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
    url = f"http://{host}:{port}"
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
    target_url = f"http://{host}:{port}"

    print_banner(host, port)

    opener_thread = threading.Thread(
        target=open_browser_delayed,
        args=(target_url, 1.2),
        daemon=True,
    )
    opener_thread.start()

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
