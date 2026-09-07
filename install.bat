@echo off
setlocal
chcp 65001 >nul 2>&1

echo ========================================
echo   YOLO26 App 安装程序 (Windows)
echo ========================================
echo.

cd /d "%~dp0"

where python >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=python"
) else (
    where py >nul 2>&1
    if errorlevel 1 (
        echo [错误] 未找到 Python 3.10-3.12，请先安装 Python。
        echo 下载地址: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PYTHON=py -3"
)

%PYTHON% tools\install_environment.py %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo 安装失败，错误代码: %EXIT_CODE%
    pause
    exit /b %EXIT_CODE%
)

echo.
echo 安装成功。可运行 venv\Scripts\yolo26-app.exe 启动。
pause
exit /b 0
