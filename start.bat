@echo off
chcp 65001 >nul
title LangGraph Travel Planner
cd /d "%~dp0"

echo ============================================================
echo   LangGraph 多智能体旅行规划 - 一键启动
echo ============================================================
echo.

REM ---- 1. 检查虚拟环境 ----
if not exist "venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 venv
    echo        请先执行：python -m venv venv
    echo        然后安装：venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM ---- 2. 检查 .env ----
if not exist ".env" (
    echo [提示] 未找到 .env 文件，将使用 Mock 模式（无需 API Key）
    echo        如需 MCP 真实高德数据，请复制 .env.example 为 .env 并填入密钥
    echo.
)

REM ---- 3. 启动服务器 ----
echo [启动] 正在启动 FastAPI 服务器...
echo.
echo   前端页面:  http://127.0.0.1:8001/ui
echo   API 文档:  http://127.0.0.1:8001/docs
echo   根路由:    http://127.0.0.1:8001/
echo.
echo   服务器启动后会自动打开浏览器
echo   按 Ctrl+C 可停止服务器
echo ============================================================
echo.

cd /d "trip_planner"

REM 3秒后自动打开浏览器（后台执行，不阻塞服务器）
start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8001/ui"

"..\venv\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8001

pause
