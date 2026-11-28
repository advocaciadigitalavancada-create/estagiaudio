#!/usr/bin/env python3
"""
drop_handler.py — Manipulador inteligente de duplo clique e arraste de múltiplos arquivos.
Funciona perfeitamente tanto com duplo-clique (abre a pasta audios e ativa monitor)
quanto arrastando 1, 2, 10 ou mais arquivos diretamente sobre o atalho na Área de Trabalho.
"""

import sys
import os
import subprocess
from pathlib import Path

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
AUDIOS_DIR = PROJECT_ROOT / "audios"
OUTPUT_DIR = PROJECT_ROOT / "output"
WATCHER_PY = PROJECT_ROOT / "watcher.py"
MAIN_PY = PROJECT_ROOT / "main.py"


def main():
    args = sys.argv[1:]

    # Caso 1: Duplo-clique no atalho (sem arquivos arrastados)
    if not args:
        print("=" * 72)
        print(" ESTAGIAUDIO - MODO PASTA DE AUDIOS")
        print("=" * 72)
        print("\nAbrindo a pasta de audios...")
        print("Basta salvar ou arrastar seus arquivos para dentro dela!")
        
        AUDIOS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # Abre a pasta audios no Windows Explorer
        os.startfile(str(AUDIOS_DIR))

        # Inicia o monitor automatico
        from watcher import run_watcher
        run_watcher(model_size="small", device="auto")
        return

    # Caso 2: Arquivos arrastados diretamente sobre o atalho
    print("=" * 72)
    print(f" ESTAGIAUDIO - TRANSCREVENDO {len(args)} ARQUIVO(S) ARRASTADO(S)")
    print("=" * 72)
    print(f" Modelo Whisper : small (Alta Precisão) | Aceleração: CUDA/GPU")
    print(f" Pasta de Saída : {OUTPUT_DIR}")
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
            str(OUTPUT_DIR),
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

    # Abre a pasta output para o usuário ver os documentos gerados
    try:
        os.startfile(str(OUTPUT_DIR))
    except Exception:
        pass

    try:
        input("\nPressione Enter para fechar esta janela...")
    except Exception:
        pass


if __name__ == "__main__":
    main()
