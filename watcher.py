#!/usr/bin/env python3
"""
watcher.py — Monitor da Pasta de Audios do Estagiaudio.
Vigia a pasta 'audios/' continuamente. Assim que voce salva ou arrasta qualquer
audio/video para ela, o arquivo e transcrito e os relatorios (.docx, .pdf, .txt, .json)
sao salvos na pasta 'output/'.
"""

import os
import sys
import time
import shutil
from pathlib import Path

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import process_file, SUPPORTED_MEDIA_EXTS

WATCH_DIR = PROJECT_ROOT / "audios"
OUTPUT_DIR = PROJECT_ROOT / "output"
DONE_DIR = WATCH_DIR / "concluidos"


def wait_for_file_ready(file_path: Path, timeout: float = 30.0, check_interval: float = 0.5) -> bool:
    """Verifica se o arquivo terminou de ser copiado/baixado comparando o tamanho."""
    start_time = time.time()
    last_size = -1
    
    while time.time() - start_time < timeout:
        try:
            if not file_path.exists():
                return False
            curr_size = file_path.stat().st_size
            if curr_size > 0 and curr_size == last_size:
                with open(file_path, "rb"):
                    pass
                return True
            last_size = curr_size
        except (PermissionError, OSError):
            pass
        time.sleep(check_interval)
    
    return False


def notify_windows():
    """Toca o som do Windows avisando que terminou."""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except Exception:
        pass


def run_watcher(
    model_size: str = "base",
    speakers: int = 0,
    language: str = "pt",
    device: str = "cpu"
):
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(" ESTAGIAUDIO - MONITOR AUTOMATICO DE AUDIOS ATIVADO")
    print("=" * 72)
    print(f" Pasta monitorada : {WATCH_DIR}")
    print(f" Pasta de saida    : {OUTPUT_DIR}")
    print(f" Arquivos prontos  : {DONE_DIR}")
    print(f" Modelo Whisper    : {model_size} | Dispositivo: {device}")
    print("=" * 72)
    print("\nBasta arrastar ou salvar seus audios dentro da pasta 'audios'.")
    print("O Estagiaudio detecta e transcreve automaticamente!\n")
    print("[Pressione Ctrl+C para encerrar o monitoramento]\n")

    while True:
        try:
            candidates = [
                f for f in WATCH_DIR.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_MEDIA_EXTS
            ]

            for media_file in candidates:
                print(f"\n[NOVO ARQUIVO DETECTADO] {media_file.name}")
                print("Aguardando conclusao da copia do arquivo...")
                
                if not wait_for_file_ready(media_file):
                    print(f"[AVISO] Nao foi possivel acessar '{media_file.name}'.")
                    continue

                print(f"Iniciando transcricao de '{media_file.name}'...")
                success = process_file(
                    file_path=media_file,
                    model_size=model_size,
                    speakers=speakers if speakers > 0 else None,
                    language=language,
                    output_dir=OUTPUT_DIR,
                    formats=["docx", "pdf", "txt", "json"],
                    device=device,
                    verbose=True
                )

                if success:
                    print(f"[OK] Transcricao de '{media_file.name}' CONCLUIDA com sucesso!")
                    notify_windows()
                    
                    # Move o audio original para a pasta de concluidos
                    dest_audio = DONE_DIR / media_file.name
                    if dest_audio.exists():
                        dest_audio = DONE_DIR / f"{media_file.stem}_{int(time.time())}{media_file.suffix}"
                    shutil.move(str(media_file), str(dest_audio))
                    print(f"Audio movido para: concluidos/{dest_audio.name}")
                    print(f"Documentos gerados em: {OUTPUT_DIR}\n")
                else:
                    print(f"[ERRO] Ocorreu um erro ao processar '{media_file.name}'.")

            time.sleep(2.0)
        except KeyboardInterrupt:
            print("\nMonitoramento encerrado pelo usuario.")
            break
        except Exception as e:
            print(f"[ERRO] Falha no monitor: {e}")
            time.sleep(3.0)


if __name__ == "__main__":
    run_watcher()
