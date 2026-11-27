#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "Starting NeuroMap 3D backend on http://127.0.0.1:8010 ..."
(cd "$ROOT/backend" && .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8010) &
BACK_PID=$!

trap 'kill "$BACK_PID" 2>/dev/null || true' EXIT INT TERM

echo "Starting NeuroMap 3D frontend on http://localhost:5173 ..."
cd "$ROOT/frontend"
pnpm dev
