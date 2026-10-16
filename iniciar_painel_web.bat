@echo off
chcp 65001 >nul
title Estagiaúdio - Painel Visual Web

echo ======================================================================
echo   🎙️ ESTAGIAÚDIO - Iniciando Interface Visual 100%% Offline
echo ======================================================================
echo.
echo   Abrindo seu navegador em http://127.0.0.1:8000 ...
echo   (Para encerrar o servidor, feche esta janela ou aperte Ctrl+C)
echo.

python "%~dp0app.py"

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ❌ Ocorreu um erro ao executar o servidor.
    pause
)
