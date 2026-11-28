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
ERROR_DIR = WATCH_DIR / "erros"
LOCK_FILE = PROJECT_ROOT / ".watcher.lock"


def is_pid_running(pid: int) -> bool:
    """Verifica se um PID especifico ainda esta ativo no Windows."""
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return False
    except Exception:
        return False


def acquire_single_instance_lock() -> bool:
    """Garante que apenas uma instancia do monitor seja executada por vez."""
    current_pid = os.getpid()
    if LOCK_FILE.exists():
        try:
            old_pid = int(LOCK_FILE.read_text(encoding="utf-8").strip())
            if old_pid != current_pid and is_pid_running(old_pid):
                print(f"\n[AVISO] O monitor do Estagiaudio ja esta em execucao (PID: {old_pid}).")
                print("Nao e necessario abrir outra janela. Encerrando esta instancia para evitar conflitos de gravacao.")
                return False
        except Exception:
            pass

    try:
        LOCK_FILE.write_text(str(current_pid), encoding="utf-8")
        import atexit
        def _cleanup():
            try:
                if LOCK_FILE.exists() and LOCK_FILE.read_text(encoding="utf-8").strip() == str(current_pid):
                    LOCK_FILE.unlink(missing_ok=True)
            except Exception:
                pass
        atexit.register(_cleanup)
        return True
    except Exception:
        return True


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
    model_size: str = "small",
    speakers: int = 0,
    language: str = "pt",
    device: str = "auto"
):
    if not acquire_single_instance_lock():
        time.sleep(2.0)
        return

    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    ERROR_DIR.mkdir(parents=True, exist_ok=True)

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

    failed_counts = {}

    while True:
        try:
            candidates = [
                f for f in WATCH_DIR.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_MEDIA_EXTS
            ]

            # Processa arquivos em ordem cronologica de adicao
            candidates.sort(key=lambda x: x.stat().st_mtime)

            for media_file in candidates:
                if failed_counts.get(media_file.name, 0) >= 3:
                    # Move para pasta de erros para nao travar a fila
                    dest_err = ERROR_DIR / media_file.name
                    try:
                        shutil.move(str(media_file), str(dest_err))
                        print(f"[AVISO] '{media_file.name}' falhou repetidamente e foi movido para 'erros/'.")
                    except Exception:
                        pass
                    continue

                print(f"\n[NOVO ARQUIVO DETECTADO] {media_file.name}")
                print("Aguardando conclusao da copia do arquivo...")
                
                if not wait_for_file_ready(media_file):
                    print(f"[AVISO] Nao foi possivel acessar '{media_file.name}'.")
                    failed_counts[media_file.name] = failed_counts.get(media_file.name, 0) + 1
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
                    if media_file.name in failed_counts:
                        del failed_counts[media_file.name]
                    
                    # Move o audio original para a pasta de concluidos
                    dest_audio = DONE_DIR / media_file.name
                    if dest_audio.exists():
                        dest_audio = DONE_DIR / f"{media_file.stem}_{int(time.time())}{media_file.suffix}"
                    shutil.move(str(media_file), str(dest_audio))
                    print(f"Audio movido para: concluidos/{dest_audio.name}")
                    print(f"Documentos gerados em: {OUTPUT_DIR}\n")
                else:
                    failed_counts[media_file.name] = failed_counts.get(media_file.name, 0) + 1
                    print(f"[ERRO] Ocorreu um erro ao processar '{media_file.name}' (tentativa {failed_counts[media_file.name]}/3).")

            time.sleep(2.0)
        except KeyboardInterrupt:
            print("\nMonitoramento encerrado pelo usuario.")
            break
        except Exception as e:
            print(f"[ERRO] Falha no monitor: {e}")
            time.sleep(3.0)


if __name__ == "__main__":
    run_watcher()
