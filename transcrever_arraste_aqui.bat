@echo off
title Estagiaudio - Transcricao Automatica

if "%~1"=="" (
    echo.
    echo ======================================================================
    echo   ESTAGIAUDIO - Modo Pasta de Audios
    echo ======================================================================
    echo.
    echo   Abrindo a pasta de audios...
    echo   Basta arrastar seus arquivos para dentro dela!
    echo.
    start "" "%~dp0audios"
    echo   Iniciando monitor automatico...
    python "%~dp0watcher.py"
    pause
    exit /b
)

echo.
echo ======================================================================
echo   ESTAGIAUDIO - Transcrevendo arquivos arrastados...
echo ======================================================================
echo.

:loop
if "%~1"=="" goto end
echo.
echo [PROCESSANDO] "%~1"
python "%~dp0main.py" -i "%~1" -o "%~dp0output" -m small -d auto -f all -v
shift
goto loop

:end

echo.
echo ======================================================================
echo   Transcricao concluida! Abrindo relatorios...
echo ======================================================================
explorer "%~dp0output"
echo.
echo Pressione qualquer tecla para encerrar...
pause >nul
