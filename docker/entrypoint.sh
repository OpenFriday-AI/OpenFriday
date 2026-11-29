#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:99}"
export SCREEN_WIDTH="${SCREEN_WIDTH:-1280}"
export SCREEN_HEIGHT="${SCREEN_HEIGHT:-720}"
export SCREEN_DEPTH="${SCREEN_DEPTH:-24}"
export XDG_RUNTIME_DIR="/tmp/runtime-friday"
mkdir -p "${XDG_RUNTIME_DIR}"
chmod 700 "${XDG_RUNTIME_DIR}"

# 1. Start session D-Bus (shared by AT-SPI2, MPRIS/playerctl, and GUI apps)
DBUS_SOCK="/tmp/friday-dbus.sock"
rm -f "${DBUS_SOCK}"
dbus-daemon --session --address="unix:path=${DBUS_SOCK}" --nofork --nopidfile --syslog-only >/tmp/dbus.log 2>&1 &
export DBUS_SESSION_BUS_ADDRESS="unix:path=${DBUS_SOCK}"

# Wait briefly for D-Bus socket
for _ in $(seq 1 20); do
    [ -S "${DBUS_SOCK}" ] && break
    sleep 0.1
done

# Persist session env so `docker exec` commands inherit DISPLAY + D-Bus + runtime dir
cat > /tmp/friday_sandbox.env <<EOF
export DISPLAY="${DISPLAY}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR}"
export GTK_MODULES="gail:atk-bridge"
export QT_ACCESSIBILITY="1"
export ACCESSIBILITY_ENABLED="1"
export NO_AT_BRIDGE="0"
export FRIDAY_LLM_ENDPOINT="${FRIDAY_LLM_ENDPOINT:-http://host.docker.internal:18089}"
export PATH="/opt/sandbox-venv/bin:\$PATH"
EOF

# 2. Start virtual X11 display (Xvfb)
Xvfb "${DISPLAY}" -screen 0 "${SCREEN_WIDTH}x${SCREEN_HEIGHT}x${SCREEN_DEPTH}" -ac +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &

# Wait for X server to accept connections
for _ in $(seq 1 30); do
    if xdpyinfo -display "${DISPLAY}" >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done

# 3. Start AT-SPI2 accessibility bus (enables pyatspi widget inspection)
if [ -x /usr/libexec/at-spi-bus-launcher ]; then
    /usr/libexec/at-spi-bus-launcher --launch-immediately >/tmp/atspi.log 2>&1 &
fi

# 4. Start lightweight window manager (Openbox)
openbox-session >/tmp/openbox.log 2>&1 &
sleep 0.3

# 5. Start PulseAudio with a virtual null sink so audio/media playback tests work
pulseaudio --start --exit-idle-time=-1 >/tmp/pulseaudio.log 2>&1 || true
pactl load-module module-null-sink sink_name=friday_virtual_out sink_properties=device.description=FridayVirtualAudio >/dev/null 2>&1 || true
pactl set-default-sink friday_virtual_out >/dev/null 2>&1 || true

# 6. Start x11vnc + noVNC so the user can watch live at http://localhost:6080/vnc.html
x11vnc -display "${DISPLAY}" -rfbport 5900 -localhost -nopw -forever -shared -bg -o /tmp/x11vnc.log >/dev/null 2>&1 || true
websockify --web=/usr/share/novnc 127.0.0.1:6080 localhost:5900 >/tmp/novnc.log 2>&1 &

echo "[jarvis-sandbox] Ready: DISPLAY=${DISPLAY} (${SCREEN_WIDTH}x${SCREEN_HEIGHT}), noVNC=http://localhost:6080/vnc.html, LLM=${FRIDAY_LLM_ENDPOINT}"
exec "$@"
