# LBM Console 开发服务器看门狗（Git Bash）
# 用法: bash frontend/dev_watchdog.sh
# 后端或前端崩溃时 2 秒内自动重启；Ctrl+C 退出。
cd "$(dirname "$0")"

BACKEND_LOG="${BACKEND_LOG:-$PWD/backend.log}"
FRONTEND_LOG="${FRONTEND_LOG:-$PWD/frontend.log}"
PY=../.venv/Scripts/python.exe
[ -f "$PY" ] || PY=../.venv/bin/python

backend_loop() {
  while true; do
    echo "[watchdog] backend starting..."
    "$PY" -m uvicorn server.main:app --host 127.0.0.1 --port 8000 2>&1 | tee -a "$BACKEND_LOG"
    echo "[watchdog] backend exited ($?), restarting in 2s..."
    sleep 2
  done
}

frontend_loop() {
  cd web
  while true; do
    echo "[watchdog] frontend starting..."
    npm run dev 2>&1 | tee -a "$FRONTEND_LOG"
    echo "[watchdog] frontend exited ($?), restarting in 2s..."
    sleep 2
  done
}

case "${1:-all}" in
  backend) backend_loop ;;
  frontend) frontend_loop ;;
  all) backend_loop & frontend_loop & wait ;;
  *) echo "usage: dev_watchdog.sh [backend|frontend|all]"; exit 1 ;;
esac
