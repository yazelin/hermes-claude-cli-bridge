#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_DIR="${HOME}/.hermes/bin"
SERVICE_DIR="${HOME}/.config/systemd/user"

echo "=== Hermes Claude CLI Bridge Installer ==="

# Install bridge script
mkdir -p "$INSTALL_DIR"
cp "$SCRIPT_DIR/bin/claude-cli-bridge.py" "$INSTALL_DIR/claude-cli-bridge.py"
chmod +x "$INSTALL_DIR/claude-cli-bridge.py"
echo "Installed: $INSTALL_DIR/claude-cli-bridge.py"

# Install systemd service
mkdir -p "$SERVICE_DIR"
cp "$SCRIPT_DIR/systemd/claude-cli-bridge.service" "$SERVICE_DIR/"
systemctl --user daemon-reload
systemctl --user enable claude-cli-bridge.service
echo "Installed: $SERVICE_DIR/claude-cli-bridge.service"

# Check dependencies
if command -v claude &>/dev/null || [ -x "$HOME/.local/bin/claude-openclaw-fix.sh" ]; then
    echo "Claude CLI: found"
else
    echo "WARNING: Claude CLI not found. Install claude or claude-openclaw-fix.sh"
fi

if command -v gemini &>/dev/null || [ -x /home/linuxbrew/.linuxbrew/bin/gemini ]; then
    echo "Gemini CLI: found (fallback enabled)"
else
    echo "INFO: Gemini CLI not found. Fallback will be disabled."
fi

echo ""
echo "=== Configuration ==="
echo "Add this to your Hermes config.yaml:"
echo ""
echo "  model:"
echo "    base_url: http://127.0.0.1:8799"
echo ""
echo "=== Start ==="
echo "  systemctl --user start claude-cli-bridge"
echo "  systemctl --user status claude-cli-bridge"
