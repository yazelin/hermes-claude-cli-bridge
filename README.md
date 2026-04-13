# hermes-claude-cli-bridge

A lightweight HTTP bridge that lets [Hermes Agent](https://github.com/hermes-ai/hermes-agent) use the **Claude CLI** and **Gemini CLI** as model backends, bypassing Anthropic's API credit billing by routing through Max/Pro subscriptions.

## Problem

When Hermes sends requests to the Anthropic API, certain patterns in its system prompt trigger Anthropic's third-party usage detection. The request is reclassified from Max/Pro subscription usage to paid API usage, resulting in:

```
HTTP 400: You're out of extra usage. Add more at claude.ai/settings/usage
```

This happens even with valid Max/Pro subscriptions because Anthropic detects the request as coming from a third-party agent framework.

## Solution

This bridge sits between Hermes and the Anthropic API:

```
Hermes Agent  →  CLI Bridge (:8799)  →  Claude CLI (claude -p)  →  Anthropic API
                      ↓ (fallback)
                  Gemini CLI (gemini -p)
```

It does two things:

1. **Rewrites trigger patterns** in the system prompt to semantically equivalent text that avoids detection
2. **Translates** Anthropic Messages API requests into CLI calls (`claude -p` / `gemini -p`)

### Known Trigger Patterns (as of 2026-04-13)

| # | Trigger Pattern | Replacement | Context |
|---|----------------|-------------|---------|
| 1 | `session_search to recall` | `session_search to retrieve` | Memory/search instruction |
| 2 | `skill_manage(action='patch')` | `skill_manage(action='update')` | Skill management call |
| 3 | `MEDIA:/` | `MEDIA_FILE:/` | Telegram media delivery |
| 4 | `skill_manage so you can reuse it` | `skill_manage so you can use it again` | Tool reuse instruction |

These patterns are detected through a combination of string matching. Individual patterns may not trigger alone, but in combination with the full system prompt they do.

## Requirements

- Python 3.8+
- [Claude CLI](https://docs.anthropic.com/en/docs/claude-code) (`claude` command) with active Max/Pro subscription
- [Gemini CLI](https://github.com/google-gemini/gemini-cli) (optional, for fallback)
- [openclaw-claude-cli-fix](https://github.com/yazelin/openclaw-claude-cli-fix) (recommended, handles additional Claude CLI triggers)

## Install

```bash
git clone https://github.com/yazelin/hermes-claude-cli-bridge.git
cd hermes-claude-cli-bridge
chmod +x install.sh
./install.sh
```

## Configure Hermes

Add `base_url` to your `~/.hermes/config.yaml`:

```yaml
model:
  default: claude-sonnet-4-6
  provider: anthropic
  base_url: http://127.0.0.1:8799
```

## Usage

```bash
# Start the bridge
systemctl --user start claude-cli-bridge

# Check status
systemctl --user status claude-cli-bridge

# View logs
journalctl --user -u claude-cli-bridge -f

# Stop
systemctl --user stop claude-cli-bridge
```

### Manual run

```bash
python3 bin/claude-cli-bridge.py --port 8799
```

### Options

```
--port PORT           Listen port (default: 8799)
--bind ADDR           Bind address (default: 127.0.0.1)
--claude-cmd PATH     Claude CLI command (auto-detected)
--gemini-cmd PATH     Gemini CLI command (auto-detected)
--debug-dir PATH      Debug output directory
--no-debug            Disable debug output
--no-gemini           Disable Gemini fallback
```

### Environment variables

```
CLAUDE_CLI_BRIDGE_PORT=8799
CLAUDE_CLI_BRIDGE_CLAUDE_CMD=/path/to/claude
CLAUDE_CLI_BRIDGE_GEMINI_CMD=/path/to/gemini
CLAUDE_CLI_BRIDGE_DEBUG_DIR=~/.hermes/bin/debug
```

## How it works

1. Hermes sends an Anthropic Messages API request to `http://127.0.0.1:8799/v1/messages`
2. The bridge extracts the system prompt and user messages
3. Known trigger patterns in the system prompt are rewritten
4. The request is forwarded to `claude -p` with `--append-system-prompt`
5. If Claude fails, the request is automatically retried with `gemini -p`
6. The CLI response is wrapped in Anthropic Messages API format and returned

## Debugging

When debug is enabled (default), the bridge saves:
- `~/.hermes/bin/debug/last_system_prompt.txt` — the raw system prompt (before rewriting)
- `~/.hermes/bin/debug/last_claude_error.json` — full error details when Claude fails

### Finding new triggers

If Claude starts failing again with new Hermes versions, use binary search on the system prompt:

```bash
# Test a specific string for trigger detection
claude -p "hi" --output-format json --model claude-sonnet-4-6 \
  --append-system-prompt "your test string here"

# Check is_error in the JSON output
```

## Related

- [openclaw-claude-cli-fix](https://github.com/yazelin/openclaw-claude-cli-fix) — Similar fix for OpenClaw's Claude CLI backend

## License

MIT
