#!/usr/bin/env bash
# Install fan_control.py and its systemd unit.
# Re-run safely; this script is idempotent.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DEST=/usr/local/bin/nvidia-gddr6-fan-control
OBSERVER_DEST=/usr/local/bin/aipc_observer.py
CASE_FANS_DEST=/usr/local/bin/case_fans.py
HONCHO_HEALTH_DEST=/usr/local/bin/honcho_health.py
UNIT_NAME=nvidia-gddr6-fan-control.service
UNIT_DEST=/etc/systemd/system/$UNIT_NAME
CONFIG_DIR=/etc/nvidia-gddr6-fan-control
CASE_FAN_CONFIG_DEST=$CONFIG_DIR/case-fans.json

if [[ $EUID -ne 0 ]]; then
    echo "This script needs root (writes to /usr/local/bin and /etc/systemd)."
    echo "Re-run with: sudo $0"
    exit 1
fi

if ! command -v tailscale >/dev/null; then
    echo "WARN: 'tailscale' not found in PATH. The unit uses --listen-tailscale;"
    echo "      install Tailscale before enabling, or edit the unit to drop the flag."
fi

if [[ ! -x /usr/local/bin/gddr6 ]] && ! command -v gddr6 >/dev/null; then
    echo "WARN: 'gddr6' binary not found. Build/install it first:"
    echo "      https://github.com/olealgoritme/gddr6"
fi

echo "Installing $BIN_DEST"
install -m 755 "$REPO_ROOT/fan_control.py" "$BIN_DEST"

echo "Installing $OBSERVER_DEST"
install -m 644 "$REPO_ROOT/aipc_observer.py" "$OBSERVER_DEST"

# aipc_observer.py imports this module (Honcho embedding health polling); it
# must sit beside it so it's importable from /usr/local/bin.
echo "Installing $HONCHO_HEALTH_DEST"
install -m 644 "$REPO_ROOT/honcho_health.py" "$HONCHO_HEALTH_DEST"

# fan_control.py imports this module (case-fan query/control); it must sit
# beside the binary so it's importable from /usr/local/bin.
echo "Installing $CASE_FANS_DEST"
install -m 644 "$REPO_ROOT/case_fans.py" "$CASE_FANS_DEST"

echo "Installing $UNIT_DEST"
install -m 644 "$REPO_ROOT/systemd/$UNIT_NAME" "$UNIT_DEST"

# Case-fan overlay (labels + which channels are settable). Seed the default on
# first install, but never clobber a host that's been hand-tuned. To re-apply
# the repo default, delete the file and re-run.
install -d -m 755 "$CONFIG_DIR"
if [[ ! -e "$CASE_FAN_CONFIG_DEST" ]]; then
    echo "Installing $CASE_FAN_CONFIG_DEST"
    install -m 644 "$REPO_ROOT/install/case-fans.json" "$CASE_FAN_CONFIG_DEST"
else
    echo "Keeping existing $CASE_FAN_CONFIG_DEST (not overwriting)"
fi

# Oncall alerts: point the observer at the notify relay (which forwards to a
# self-hosted ntfy and texts oncall alerts when ntfy is down) when the relay
# token is on this host. The token stays outside the repo (it is a secret); the
# env file is root-only. Without a token, the observer keeps its ntfy.sh default.
NTFY_ENV_DEST=$CONFIG_DIR/ntfy.env
NTFY_TOKEN_FILE=${NTFY_TOKEN_FILE:-$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)/.secrets/NOTIFY_RELAY_TOKEN}
if [[ -r "$NTFY_TOKEN_FILE" ]]; then
    # Use the relay over loopback when this host runs it (no tailnet
    # dependency); otherwise reach it over the tailnet by MagicDNS name.
    if python3 -c 'import urllib.request,sys; urllib.request.urlopen("http://127.0.0.1:2587/v1/health", timeout=3)' 2>/dev/null; then
        ntfy_server=${NTFY_SELF_SERVER:-http://127.0.0.1:2587}
    else
        ntfy_server=${NTFY_SELF_SERVER:-http://aipc:2587}
    fi
    echo "Installing $NTFY_ENV_DEST (oncall alerts -> $ntfy_server)"
    ( umask 077
      printf 'AIPC_OBSERVER_NTFY_SERVER=%s\nAIPC_OBSERVER_NTFY_TOKEN=%s\n' \
          "$ntfy_server" "$(tr -d '[:space:]' < "$NTFY_TOKEN_FILE")" > "$NTFY_ENV_DEST.tmp" )
    mv "$NTFY_ENV_DEST.tmp" "$NTFY_ENV_DEST"
else
    echo "No notify-relay token at $NTFY_TOKEN_FILE; oncall alerts keep the ntfy.sh default"
fi

# Ensure the state directory exists with sensible permissions.
install -d -m 755 /var/lib/nvidia-gddr6-fan-control

systemctl daemon-reload
systemctl enable "$UNIT_NAME"

# If the service is already running, restart to pick up the new binary.
if systemctl is-active --quiet "$UNIT_NAME"; then
    echo "Restarting running service"
    systemctl restart "$UNIT_NAME"
else
    echo "Starting service"
    systemctl start "$UNIT_NAME"
fi

echo
echo "Done. Useful commands:"
echo "  systemctl status $UNIT_NAME"
echo "  journalctl -u $UNIT_NAME -f"
echo "  systemctl restart $UNIT_NAME"
echo "  systemctl disable --now $UNIT_NAME    # to stop auto-start"
