@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ================================================================
echo   光伏无人机红外巡检智能诊断软件 (PV-ThermoSeg · Windows 版)
echo ================================================================

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :RUN_APP

echo [首次启动] 正在检测本机 Python 环境并自动配置轻量依赖（约 90MB，无需安装 PyTorch）...
where py >nul 2>nul
if %errorlevel%==0 (
    set "SYS_PY=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "SYS_PY=python"
    ) else (
        echo [错误] 未检测到 Python 3.10~3.12！
        echo 请先从 https://www.python.org/downloads/ 安装 Python（安装时务必勾选 Add Python to PATH），再双击本脚本。
        pause
        exit /b 1
    )
)

%SYS_PY% -m venv .venv
if %errorlevel% neq 0 (
    echo [错误] 创建虚拟环境失败，请检查 Python 安装是否完整。
    pause
    exit /b 1
)

echo [首次启动] 正在安装轻量运行组件（使用清华镜像加速）...
"%VENV_PY%" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"%VENV_PY%" -m pip install -r requirements-lite.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if %errorlevel% neq 0 (
    echo [提示] 镜像源安装异常，正在回退默认 PyPI 源重试...
    "%VENV_PY%" -m pip install -r requirements-lite.txt
)

:RUN_APP
echo [启动中] 正在打开软件桌面窗口，使用期间请勿关闭本黑色窗口...
"%VENV_PY%" pv_inspector_app.py %*
if %errorlevel% neq 0 pause
