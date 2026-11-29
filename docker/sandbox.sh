#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.yml"
CONTAINER_NAME="jarvis-sandbox"

usage() {
    cat <<'EOF'
Usage: ./docker/sandbox.sh <command> [args...]

Commands:
  up                Build (if needed) and start the GUI desktop sandbox
  build             Rebuild the sandbox Docker image
  down              Stop and remove the sandbox container
  reset             Recreate a fresh sandbox container
  status            Check sandbox health, X11, D-Bus, noVNC, and host llama-server
  exec <cmd...>     Run a command inside the sandbox with DISPLAY & D-Bus loaded
  shell             Open an interactive bash shell inside the sandbox
  firefox [url]     Launch Firefox inside the sandbox virtual display
EOF
}

cmd="${1:-help}"
shift || true

case "${cmd}" in
    up)
        docker compose -f "${COMPOSE_FILE}" up -d --build
        echo "Live desktop view: http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale"
        ;;
    build)
        docker compose -f "${COMPOSE_FILE}" build
        ;;
    down)
        docker compose -f "${COMPOSE_FILE}" down
        ;;
    reset)
        docker compose -f "${COMPOSE_FILE}" down
        docker compose -f "${COMPOSE_FILE}" up -d --force-recreate
        ;;
    status)
        if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "Container '${CONTAINER_NAME}' is NOT running. Run: ./docker/sandbox.sh up"
            exit 1
        fi
        docker exec "${CONTAINER_NAME}" bash -lc '
            source /tmp/friday_sandbox.env
            echo "Container: running"
            echo "DISPLAY: ${DISPLAY} ($(xdpyinfo -display "${DISPLAY}" 2>/dev/null | awk "/dimensions:/ {print \$2}" || echo unavailable))"
            echo "D-Bus: ${DBUS_SESSION_BUS_ADDRESS}"
            echo "Firefox: $(firefox --version 2>/dev/null || echo missing)"
            echo "Tesseract: $(tesseract --version 2>/dev/null | head -n 1 || echo missing)"
            echo "Python: $(python3 --version)"
            if curl -fsS --max-time 2 "${FRIDAY_LLM_ENDPOINT}/health" >/dev/null 2>&1 || curl -fsS --max-time 2 "${FRIDAY_LLM_ENDPOINT}/v1/models" >/dev/null 2>&1; then
                echo "Host llama-server (${FRIDAY_LLM_ENDPOINT}): REACHABLE"
            else
                echo "Host llama-server (${FRIDAY_LLM_ENDPOINT}): UNREACHABLE (start llama-server on host with --host 0.0.0.0 --port 18089)"
            fi
        '
        echo "noVNC URL: http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale"
        ;;
    exec)
        if [ "$#" -eq 0 ]; then
            echo "Error: provide a command to execute." >&2
            exit 1
        fi
        docker exec -i "${CONTAINER_NAME}" bash -lc 'source /tmp/friday_sandbox.env && exec "$@"' -- "$@"
        ;;
    shell)
        docker exec -it "${CONTAINER_NAME}" bash -lc 'source /tmp/friday_sandbox.env && exec bash'
        ;;
    firefox)
        url="${1:-about:blank}"
        docker exec -d "${CONTAINER_NAME}" bash -lc 'source /tmp/friday_sandbox.env && nohup firefox --new-window "$1" >/tmp/firefox.log 2>&1 &' -- "${url}"
        echo "Launched Firefox in sandbox (${url}). View at http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale"
        ;;
    *)
        usage
        ;;
esac
