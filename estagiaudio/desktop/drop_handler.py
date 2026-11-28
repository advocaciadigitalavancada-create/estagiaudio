"""
estagiaudio.desktop.drop_handler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Handles double-click (opens audios/ and starts watcher) and multi-file
drag-and-drop over the Desktop shortcut via isolated CLI subprocesses.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from estagiaudio.desktop.watcher import run_watcher
from estagiaudio.paths import AUDIOS_DIR, MAIN_PY, OUTPUT_DIR


def main(
    argv: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    wait_for_exit: bool = True,
    open_output_folder: bool = True,
) -> int:
    args = sys.argv[1:] if argv is None else argv
    target_output = output_dir or OUTPUT_DIR

    # Caso 1: Duplo-clique no atalho (sem arquivos arrastados)
    if not args:
        print("=" * 72)
        print(" ESTAGIAUDIO - MODO PASTA DE AUDIOS")
        print("=" * 72)
        print("\nAbrindo a pasta de audios...")
        print("Basta salvar ou arrastar seus arquivos para dentro dela!")

        AUDIOS_DIR.mkdir(parents=True, exist_ok=True)
        target_output.mkdir(parents=True, exist_ok=True)

        os.startfile(str(AUDIOS_DIR))
        run_watcher(model_size="small", device="auto")
        return 0

    # Caso 2: Arquivos arrastados diretamente sobre o atalho
    print("=" * 72)
    print(f" ESTAGIAUDIO - TRANSCREVENDO {len(args)} ARQUIVO(S) ARRASTADO(S)")
    print("=" * 72)
    print(" Modelo Whisper : small (Alta Precisão) | Aceleração: CUDA/GPU")
    print(f" Pasta de Saída : {target_output}")
    print("=" * 72 + "\n")

    total = len(args)
    success_count = 0

    for idx, file_arg in enumerate(args, 1):
        file_path = Path(file_arg)
        print(f"\n[{idx}/{total}] Processando: {file_path.name}")

        cmd = [
            sys.executable,
            str(MAIN_PY),
            "-i",
            str(file_path),
            "-o",
            str(target_output),
            "-m",
            "small",
            "-d",
            "auto",
            "-f",
            "all",
            "-v",
        ]

        result = subprocess.run(cmd)
        if result.returncode == 0:
            success_count += 1

    print("\n" + "=" * 72)
    if success_count == total:
        print(f" [OK] Transcricao concluida com sucesso ({success_count}/{total} arquivos)!")
    else:
        print(f" [AVISO] Processamento finalizado: {success_count}/{total} arquivos concluidos com sucesso.")
    print("=" * 72)

    if open_output_folder:
        try:
            os.startfile(str(target_output))
        except Exception:
            pass

    if wait_for_exit:
        try:
            input("\nPressione Enter para fechar esta janela...")
        except Exception:
            pass

    return 0 if success_count == total else 1
