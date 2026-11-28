"""
estagiaudio.desktop.watcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Continuous folder watcher for Estagiaúdio: monitors 'audios/',
runs offline transcription/export, and moves processed files to 'concluidos/' or 'erros/'.
"""

import atexit
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Optional

from estagiaudio.constants import SUPPORTED_MEDIA_EXTS
from estagiaudio.paths import AUDIOS_DIR, DONE_DIR, ERROR_DIR, LOCK_FILE, OUTPUT_DIR
from estagiaudio.pipeline import process_and_export_file

WATCH_DIR = AUDIOS_DIR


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


def acquire_single_instance_lock(lock_file: Optional[Path] = None) -> bool:
    """Garante que apenas uma instancia do monitor seja executada por vez."""
    target_lock = lock_file or LOCK_FILE
    current_pid = os.getpid()
    if target_lock.exists():
        try:
            old_pid = int(target_lock.read_text(encoding="utf-8").strip())
            if old_pid != current_pid and is_pid_running(old_pid):
                print(f"\n[AVISO] O monitor do Estagiaudio ja esta em execucao (PID: {old_pid}).")
                print("Nao e necessario abrir outra janela. Encerrando esta instancia para evitar conflitos de gravacao.")
                return False
        except Exception:
            pass

    try:
        target_lock.write_text(str(current_pid), encoding="utf-8")

        def _cleanup():
            try:
                if target_lock.exists() and target_lock.read_text(encoding="utf-8").strip() == str(current_pid):
                    target_lock.unlink(missing_ok=True)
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
    device: str = "auto",
    watch_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    lock_file: Optional[Path] = None,
    max_iterations: Optional[int] = None,
    poll_interval: float = 2.0,
):
    if not acquire_single_instance_lock(lock_file=lock_file):
        time.sleep(2.0)
        return

    active_watch_dir = watch_dir or WATCH_DIR
    active_output_dir = output_dir or OUTPUT_DIR
    active_done_dir = active_watch_dir / "concluidos" if watch_dir else DONE_DIR
    active_error_dir = active_watch_dir / "erros" if watch_dir else ERROR_DIR

    active_watch_dir.mkdir(parents=True, exist_ok=True)
    active_output_dir.mkdir(parents=True, exist_ok=True)
    active_done_dir.mkdir(parents=True, exist_ok=True)
    active_error_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(" ESTAGIAUDIO - MONITOR AUTOMATICO DE AUDIOS ATIVADO")
    print("=" * 72)
    print(f" Pasta monitorada : {active_watch_dir}")
    print(f" Pasta de saida    : {active_output_dir}")
    print(f" Arquivos prontos  : {active_done_dir}")
    print(f" Modelo Whisper    : {model_size} | Dispositivo: {device}")
    print("=" * 72)
    print("\nBasta arrastar ou salvar seus audios dentro da pasta 'audios'.")
    print("O Estagiaudio detecta e transcreve automaticamente!\n")
    print("[Pressione Ctrl+C para encerrar o monitoramento]\n")

    failed_counts: Dict[str, int] = {}
    iterations = 0

    while max_iterations is None or iterations < max_iterations:
        iterations += 1
        try:
            candidates = [
                f
                for f in active_watch_dir.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_MEDIA_EXTS
            ]
            candidates.sort(key=lambda x: x.stat().st_mtime)

            for media_file in candidates:
                if failed_counts.get(media_file.name, 0) >= 3:
                    dest_err = active_error_dir / media_file.name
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
                success = process_and_export_file(
                    file_path=media_file,
                    model_size=model_size,
                    speakers=speakers if speakers > 0 else None,
                    language=language,
                    output_dir=active_output_dir,
                    formats=["docx", "pdf", "txt", "json"],
                    device=device,
                    verbose=True,
                )

                if success:
                    print(f"[OK] Transcricao de '{media_file.name}' CONCLUIDA com sucesso!")
                    notify_windows()
                    failed_counts.pop(media_file.name, None)

                    dest_audio = active_done_dir / media_file.name
                    if dest_audio.exists():
                        dest_audio = active_done_dir / f"{media_file.stem}_{int(time.time())}{media_file.suffix}"
                    shutil.move(str(media_file), str(dest_audio))
                    print(f"Audio movido para: concluidos/{dest_audio.name}")
                    print(f"Documentos gerados em: {active_output_dir}\n")
                else:
                    failed_counts[media_file.name] = failed_counts.get(media_file.name, 0) + 1
                    print(
                        f"[ERRO] Ocorreu um erro ao processar '{media_file.name}' "
                        f"(tentativa {failed_counts[media_file.name]}/3)."
                    )

            if max_iterations is None or iterations < max_iterations:
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            print("\nMonitoramento encerrado pelo usuario.")
            break
        except Exception as e:
            print(f"[ERRO] Falha no monitor: {e}")
            if max_iterations is None or iterations < max_iterations:
                time.sleep(3.0)
