"""
criar_atalhos.py — Cria uma única pasta de transcrição na Área de Trabalho com ícone personalizado.
"""
import ctypes
import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ICON_PATH = PROJECT_ROOT / "estagiaudio.ico"
AUDIOS_DIR = PROJECT_ROOT / "audios"
OUTPUT_DIR = PROJECT_ROOT / "output"
BAT_DRAGDROP = PROJECT_ROOT / "transcrever_arraste_aqui.bat"
DROP_HANDLER_PY = PROJECT_ROOT / "drop_handler.py"
WATCHER_PY = PROJECT_ROOT / "watcher.py"

def get_desktop_paths():
    desktops = []
    # Verifica caminhos possíveis da Área de Trabalho
    d_official = Path.home() / "OneDrive" / "Área de Trabalho"
    d_desktop = Path.home() / "OneDrive" / "Desktop"
    d_local = Path.home() / "Desktop"
    
    for d in [d_official, d_desktop, d_local]:
        if d.exists() and d not in desktops:
            desktops.append(d)
    return desktops

def get_startup_path():
    cmd = 'powershell -NoProfile -Command "[Environment]::GetFolderPath(\'Startup\')"'
    res = subprocess.run(cmd, capture_output=True, text=True, shell=True)
    out = res.stdout.strip()
    if out and Path(out).exists():
        return Path(out)
    return None

def create_shortcut(lnk_path: Path, target_path: Path, icon_path: Path = None, arguments: str = "", working_dir: Path = None, description: str = ""):
    if working_dir is None:
        working_dir = target_path.parent if target_path.is_file() else target_path

    if icon_path:
        clean_icon = str(icon_path).replace("'", "''")
        icon_str = f"$Shortcut.IconLocation = '{clean_icon},0'"
    else:
        icon_str = ""

    target_str = str(target_path).replace("'", "''")
    args_str = arguments.replace("'", "''")
    work_str = str(working_dir).replace("'", "''")
    lnk_str = str(lnk_path).replace("'", "''")
    desc_str = description.replace("'", "''")

    ps_script = f"""
$WshShell = New-Object -comObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut('{lnk_str}')
$Shortcut.TargetPath = '{target_str}'
$Shortcut.Arguments = '{args_str}'
$Shortcut.WorkingDirectory = '{work_str}'
{icon_str}
$Shortcut.Description = '{desc_str}'
$Shortcut.Save()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)

def main():
    AUDIOS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Atalho interno para ver transcrições prontas dentro de audios
    create_shortcut(
        lnk_path=AUDIOS_DIR / "Ver Arquivos Transcritos (Pasta de Saida).lnk",
        target_path=OUTPUT_DIR,
        icon_path=ICON_PATH,
        description="Abrir pasta onde estao salvos os arquivos docx, pdf e txt"
    )

    # 2. Inicialização do monitor em segundo plano via Startup
    startup_dir = get_startup_path()
    if startup_dir:
        pythonw_path = Path("C:/Python314/pythonw.exe")
        if not pythonw_path.exists():
            pythonw_path = Path(sys.executable).parent / "pythonw.exe"
        if pythonw_path.exists():
            create_shortcut(
                lnk_path=startup_dir / "Estagiaudio_Monitor.lnk",
                target_path=pythonw_path,
                arguments=f'"{str(WATCHER_PY)}"',
                working_dir=PROJECT_ROOT,
                description="Monitor automatico de audios do Estagiaudio"
            )

    # 3. Cria UMA ÚNICA pasta/atalho na Área de Trabalho com o nome simples e ícone legal
    desktops = get_desktop_paths()
    for d in desktops:
        # Remove todos os atalhos antigos para garantir que só fique um
        for f in d.iterdir():
            name = f.name.lower()
            if any(k in name for k in ['audio', 'transcrever', 'estagia']) and f.suffix.lower() == '.lnk':
                try:
                    f.unlink()
                except Exception:
                    pass

        # Cria a única pasta/atalho: "Transcrever Audios"
        # Usamos python.exe chamando drop_handler.py para contornar a limitação do Windows
        # de repassar apenas 1 arquivo para arquivos .bat ao arrastar múltiplos arquivos.
        lnk_principal = d / "Transcrever Audios.lnk"
        create_shortcut(
            lnk_path=lnk_principal,
            target_path=Path(sys.executable),
            arguments=f'"{str(DROP_HANDLER_PY)}"',
            icon_path=ICON_PATH,
            working_dir=PROJECT_ROOT,
            description="Arraste múltiplos arquivos de áudio aqui ou abra com duplo clique"
        )
        print(f"Criado em {d.name}: {lnk_principal.name}")

    # Atualiza a Área de Trabalho do Windows instantaneamente
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    print("Área de Trabalho atualizada com sucesso!")

if __name__ == "__main__":
    main()
