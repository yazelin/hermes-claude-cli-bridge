#!/usr/bin/env bash
set -euo pipefail

echo "=== Hermes Claude CLI Bridge Uninstaller ==="

systemctl --user stop claude-cli-bridge.service 2>/dev/null || true
systemctl --user disable claude-cli-bridge.service 2>/dev/null || true
rm -f "${HOME}/.config/systemd/user/claude-cli-bridge.service"
systemctl --user daemon-reload
echo "Removed systemd service"

rm -f "${HOME}/.hermes/bin/claude-cli-bridge.py"
echo "Removed bridge script"

echo ""
echo "Don't forget to remove base_url from your Hermes config.yaml:"
echo "  model:"
echo "    base_url:    # remove this line"
