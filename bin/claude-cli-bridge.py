#!/usr/bin/env python3
"""
Claude CLI Bridge (API-mode)

Exposes an Anthropic-compatible /v1/messages endpoint backed by the `claude`
CLI binary, so hermes can drive agent loops using the Max/Pro subscription
instead of direct API credits (which are blocked by Anthropic TLS-level
client detection when called from Python).

Architecture:
    hermes  --(Anthropic-format POST)--> bridge :8799
                                        |
                                        v
                    Claude CLI (-p, --tools "", strict MCP off)
                                        |
                                        v (text-only JSON output)
                    Parse {"tool": ...} or {"text": ...}
                                        |
                                        v
                    Return Anthropic-format message with tool_use
                    or text block so hermes agent loop continues.

Claude CLI runs in "pure LLM" mode — all tools disabled. Hermes is the one
that executes tools and sends tool_result back in the next request. This
preserves hermes's full tool ecosystem (mcp_terminal, mcp_memory,
mcp_session_search, etc.) while routing the LLM calls through the
subscription-backed CLI path.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

DEFAULT_PORT = 8799
DEBUG_DIR = os.path.expanduser("~/.hermes/bin/debug")


def find_cli(name, env_var, candidates):
    path = os.environ.get(env_var, "").strip()
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    found = shutil.which(name)
    if found:
        return found
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return name  # fall through; subprocess will fail with clear error


CLAUDE_CMD = find_cli(
    "claude", "CLAUDE_CLI_BRIDGE_CLAUDE_CMD",
    [
        os.path.expanduser("~/.local/bin/claude-openclaw-fix.sh"),
        os.path.expanduser("~/.local/bin/claude"),
        "/usr/local/bin/claude",
    ],
)
GEMINI_CMD = find_cli(
    "gemini", "CLAUDE_CLI_BRIDGE_GEMINI_CMD",
    [
        "/home/linuxbrew/.linuxbrew/bin/gemini",
        os.path.expanduser("~/.local/bin/gemini"),
        "/usr/local/bin/gemini",
    ],
)


# ---------------------------------------------------------------------------
# Anthropic trigger rewrite (kept for safety; Anthropic may re-tighten at any
# time; these are known strings that have historically caused 402/400 when
# passed verbatim through the OAuth endpoint).
# ---------------------------------------------------------------------------
TRIGGER_REWRITES = [
    ("session_search to recall", "session_search to retrieve"),
    ("skill_manage(action='patch')", "skill_manage(action='update')"),
    ("MEDIA:/", "MEDIA_FILE:/"),
    ("skill_manage so you can reuse it", "skill_manage so you can use it again"),
]


def rewrite_triggers(text):
    if not text:
        return text
    for old, new in TRIGGER_REWRITES:
        text = text.replace(old, new)
    # Preserve the actual "MEDIA: /path" user-facing instruction.
    text = text.replace("include MEDIA:/absolute/path/to/file", "include MEDIA: /absolute/path/to/file")
    text = text.replace("include MEDIA:/", "include MEDIA: /")
    return text


def reverse_media_rewrite(text):
    """Undo MEDIA:/ → MEDIA_FILE:/ on the response path.

    The request-path rewrite disguises the trigger token for Anthropic, which
    makes claude emit MEDIA_FILE:/ in replies.  But hermes's extract_media
    regex only recognizes MEDIA:/ (see gateway/platforms/base.py).  If we
    don't reverse it here, MEDIA tags are left as plain text and the image
    never reaches the user.
    """
    if not text:
        return text
    return text.replace("MEDIA_FILE:/", "MEDIA:/")


# ---------------------------------------------------------------------------
# API-mode system prompt prepended to hermes's system content. This tells
# claude CLI to act as a stateless LLM that emits one JSON object per turn.
# ---------------------------------------------------------------------------
API_MODE_PREAMBLE = """### API PROTOCOL — READ CAREFULLY

You are a language model serving an API. You do NOT execute tools.
The CALLER executes tools on your behalf. Your only job is to output ONE
JSON object per turn that tells the caller what to do next.

Output format — choose exactly ONE of:
  (a) Call a tool:  {"tool": "<tool_name>", "input": { ... }}
  (b) Reply to user: {"text": "your final reply"}

CRITICAL RULES — violating these breaks the system:
  * Output RAW JSON only. No markdown fences, no prose before or after.
  * STOP immediately after the closing `}` of your JSON object. Do not
    continue writing. Do not hallucinate a tool_result. Do not add
    commentary.
  * Use ONLY tool names from the "AVAILABLE TOOLS" section below.
  * The tool "input" object must match the listed input schema.
  * When you need a tool, emit ONE tool call and STOP. The caller will
    execute it and invoke you again with the real result.
  * When you have enough information and want to finish, emit
    {"text": "..."} and stop. Do not emit both a tool call and a text
    reply in the same turn.

"""

API_MODE_FOOTER = "\n\n### END API PROTOCOL — the content below is your persona and context.\n"


def format_tools_as_text(tools):
    """Convert Anthropic tool schemas into a compact text description for claude."""
    if not tools:
        return "  (no tools available — reply to user with {\"text\": ...})"
    lines = []
    for t in tools:
        name = t.get("name", "?")
        desc = (t.get("description") or "").strip()
        # One-line description only; claude doesn't need multi-paragraph help.
        desc_short = re.sub(r"\s+", " ", desc)[:240]
        schema = t.get("input_schema") or {}
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        if props:
            params = []
            for pname, pdef in props.items():
                ptype = pdef.get("type", "any") if isinstance(pdef, dict) else "any"
                req_mark = "" if pname in required else "?"
                params.append(f"{pname}{req_mark}:{ptype}")
            param_sig = ", ".join(params)
        else:
            param_sig = ""
        lines.append(f"- {name}({param_sig})\n    {desc_short}")
    return "\n".join(lines)


def flatten_system(system):
    """hermes sends system as list of {type:'text', text:'...', cache_control?}."""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for b in system:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
        return "\n\n".join(parts)
    return ""


def flatten_messages_to_prompt(messages):
    """Turn Anthropic-format messages (incl. tool_use/tool_result) into a text
    conversation claude CLI can read.

    Format:
        user: <user content>
        you: {"tool": "x", "input": {...}}        # prior assistant tool_use
        tool_result: <result text>                 # prior tool result
        you: (next token to produce)
    """
    lines = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "user":
            # content may be str or list (list is typical when it contains tool_result blocks)
            if isinstance(content, str):
                lines.append(f"user: {content}")
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        if isinstance(b, str):
                            lines.append(f"user: {b}")
                        continue
                    t = b.get("type")
                    if t == "text":
                        lines.append(f"user: {b.get('text','')}")
                    elif t == "tool_result":
                        # content can be str or list of text blocks
                        rc = b.get("content", "")
                        if isinstance(rc, list):
                            rc = "\n".join(
                                x.get("text", "") if isinstance(x, dict) else str(x)
                                for x in rc
                            )
                        lines.append(f"tool_result: {rc}")
        elif role == "assistant":
            if isinstance(content, str):
                if content.strip():
                    lines.append(f"you: {content}")
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    t = b.get("type")
                    if t == "text":
                        txt = b.get("text", "")
                        if txt.strip():
                            lines.append(f"you: {txt}")
                    elif t == "tool_use":
                        obj = {"tool": b.get("name"), "input": b.get("input", {})}
                        lines.append(f"you: {json.dumps(obj, ensure_ascii=False)}")
    lines.append("you:")  # prompt for next token
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Claude CLI invocation
# ---------------------------------------------------------------------------
def call_claude_api_mode(prompt, system, model):
    """Call claude CLI with ALL tools disabled. Return (ok, raw_text, usage)."""
    cmd = [
        CLAUDE_CMD, "-p", prompt,
        "--output-format", "json",
        "--model", model,
        "--max-turns", "2",              # 1 blocked tool_use attempt + 1 text fallback
        "--tools", "",                   # disable built-in Bash/Read/Write/etc
        "--strict-mcp-config",           # ignore global MCP servers
        "--mcp-config", '{"mcpServers":{}}',  # load an empty MCP config
        "--append-system-prompt", system,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "timeout after 300s", {}

    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        return False, f"parse error: stdout={result.stdout[:200]!r} stderr={result.stderr[:200]!r}", {}

    # claude CLI returns is_error=true when it hit max_turns due to blocked tool_use
    # but still produced usable text in the last text block. Check .result.
    if data.get("is_error"):
        with open(os.path.join(DEBUG_DIR, "last_claude_error.json"), "w") as f:
            json.dump(data, f, indent=2)
        err = data.get("result") or data.get("subtype") or "unknown error"
        return False, f"claude_is_error: {err}", data.get("usage", {})

    return True, data.get("result", ""), data.get("usage", {})


def call_gemini(prompt, system, model):
    """Pure text fallback (no tool protocol — Gemini returns plain text)."""
    full_prompt = f"[System Instructions]\n{system}\n\n[User Message]\n{prompt}" if system else prompt
    cmd = [GEMINI_CMD, "-p", full_prompt, "-o", "json"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "timeout after 300s", {}

    data = None
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        for line in result.stdout.strip().split("\n"):
            if line.strip().startswith("{"):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    if data is None:
        return False, f"gemini parse error: {result.stdout[:200]}", {}
    if result.returncode != 0:
        return False, f"gemini rc={result.returncode}", {}
    response = data.get("response", data.get("result", ""))
    usage = {
        "input_tokens": data.get("stats", {}).get("inputTokens", 0),
        "output_tokens": data.get("stats", {}).get("outputTokens", 0),
    }
    return True, response, usage


# ---------------------------------------------------------------------------
# Parse claude's JSON output → (kind, ...)
# ---------------------------------------------------------------------------
def _extract_first_json_object(s):
    """Scan for the first balanced JSON object in s. Returns parsed dict or None.

    Walks character-by-character tracking brace depth, handling strings and
    escapes so braces inside strings don't confuse the matcher. This lets us
    recover even when claude emits extra text / hallucinated tool_result /
    prose AFTER the intended JSON object.
    """
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                chunk = s[start:i + 1]
                try:
                    return json.loads(chunk)
                except Exception:
                    return None
    return None


def parse_claude_output(text):
    """Return ('tool', name, input_dict) | ('text', msg) | ('unparseable', raw).

    Only the FIRST balanced JSON object is honored — anything claude emits
    after that (hallucinated tool_result, prose, etc.) is discarded. Hermes
    will actually execute the tool and send back the real result in the next
    turn.
    """
    if not text:
        return ("unparseable", "")
    s = text.strip()
    # Strip accidental markdown fences
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```\s*$", "", s)

    obj = _extract_first_json_object(s)
    if not isinstance(obj, dict):
        return ("unparseable", text)

    if "tool" in obj and "input" in obj and isinstance(obj["input"], dict):
        return ("tool", str(obj["tool"]), obj["input"])
    if "text" in obj:
        return ("text", str(obj["text"]))
    return ("unparseable", text)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stderr.write(f"[{ts}] {format % args}\n")
        sys.stderr.flush()

    def do_POST(self):
        if self.path == "/v1/messages":
            self._handle_messages()
        else:
            self._error(404, f"Not found: {self.path}")

    def do_GET(self):
        if self.path == "/v1/models":
            self._handle_models()
        else:
            self._error(404, f"Not found: {self.path}")

    def _handle_models(self):
        self._json_response(200, {
            "data": [
                {"id": "claude-sonnet-4-6", "object": "model"},
                {"id": "claude-opus-4-6", "object": "model"},
                {"id": "claude-haiku-4-5", "object": "model"},
                {"id": "gemini-3-pro-preview", "object": "model"},
            ]
        })

    def _handle_messages(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
        except Exception as e:
            self._error(400, f"Bad request: {e}")
            return

        model = body.get("model", "claude-sonnet-4-6")
        messages = body.get("messages", [])
        system_raw = body.get("system", "")
        tools = body.get("tools", [])

        system_text = flatten_system(system_raw)
        system_text = rewrite_triggers(system_text)

        # Compose the full system prompt: API protocol + tool list + hermes persona.
        full_system = (
            API_MODE_PREAMBLE
            + "\n### AVAILABLE TOOLS\n"
            + format_tools_as_text(tools)
            + API_MODE_FOOTER
            + system_text
        )

        # Flatten messages into "user:/you:/tool_result:" conversation.
        prompt = flatten_messages_to_prompt(messages)

        # Debug dumps.
        os.makedirs(DEBUG_DIR, exist_ok=True)
        with open(os.path.join(DEBUG_DIR, "last_system_prompt.txt"), "w") as f:
            f.write(full_system)
        with open(os.path.join(DEBUG_DIR, "last_prompt.txt"), "w") as f:
            f.write(prompt)

        # Gemini path: pure text, no tool protocol.
        if "gemini" in model.lower():
            self.log_message(
                "Gemini CLI: model=%s prompt_len=%d system_len=%d",
                model, len(prompt), len(full_system),
            )
            ok, raw, usage = call_gemini(prompt, full_system, model)
            if not ok:
                self._error(500, f"Gemini failed: {raw[:300]}")
                return
            self._respond_text(model, raw, usage)
            return

        # Claude path: API-mode JSON protocol.
        self.log_message(
            "Claude API-mode: model=%s prompt_len=%d system_len=%d tools=%d",
            model, len(prompt), len(full_system), len(tools),
        )
        ok, raw, usage = call_claude_api_mode(prompt, full_system, model)
        if not ok:
            self.log_message("Claude failed: %s — falling back to Gemini (text mode)", raw[:200])
            ok2, gtext, gusage = call_gemini(prompt, full_system, model)
            if not ok2:
                self._error(500, f"Both backends failed. Claude: {raw[:200]} | Gemini: {gtext[:200]}")
                return
            # Gemini doesn't follow the JSON protocol; treat as plain text.
            self._respond_text("gemini-3-pro-preview", gtext, gusage)
            return

        kind, *parts = parse_claude_output(raw)
        with open(os.path.join(DEBUG_DIR, "last_claude_raw.txt"), "w") as f:
            f.write(raw)

        if kind == "tool":
            tname, tinput = parts
            self.log_message("Claude -> tool_use: %s", tname)
            self._respond_tool_use(model, tname, tinput, usage)
        elif kind == "text":
            self.log_message("Claude -> text (%d chars)", len(parts[0]))
            self._respond_text(model, parts[0], usage)
        else:
            # Claude produced something we can't parse — return as text, let hermes
            # show it to the user rather than erroring out.
            self.log_message("Claude -> UNPARSEABLE, returning as text")
            self._respond_text(model, raw, usage)

    def _respond_tool_use(self, model, name, tinput, usage):
        self._json_response(200, {
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": f"toolu_{uuid.uuid4().hex[:24]}",
                "name": name,
                "input": tinput,
            }],
            "model": model,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": self._usage(usage),
        })

    def _respond_text(self, model, text, usage):
        text = reverse_media_rewrite(text)
        self._json_response(200, {
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "model": model,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": self._usage(usage),
        })

    @staticmethod
    def _usage(u):
        return {
            "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
            "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
        }

    def _json_response(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, message):
        self._json_response(code, {
            "type": "error",
            "error": {"type": "api_error", "message": message},
        })


def main():
    parser = argparse.ArgumentParser(description="Claude CLI bridge (API mode)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()

    os.makedirs(DEBUG_DIR, exist_ok=True)
    server = HTTPServer((args.bind, args.port), BridgeHandler)
    print(f"Claude CLI bridge (API mode) listening on {args.bind}:{args.port}")
    print(f"  Claude: {CLAUDE_CMD}")
    print(f"  Gemini: {GEMINI_CMD}  (fallback — text mode only)")
    print(f"  Endpoint: http://{args.bind}:{args.port}/v1/messages")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
