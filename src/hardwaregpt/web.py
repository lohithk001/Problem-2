"""Minimal, dependency-free local web UI and JSON API for HardwareGPT."""

from __future__ import annotations

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hardwaregpt.assistant import HardwareAssistant

_MAX_REQUEST_BYTES = 16_384

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>HardwareGPT — Linux Hardware Assistant</title>
  <style>
    :root {
      --bg-light: #f6f7f9;
      --bg-dark: #0f1115;
      --surface-light: #ffffff;
      --surface-dark: #171b22;
      --surface-alt-light: #eef1f5;
      --surface-alt-dark: #202631;
      --text-light: #171a1f;
      --text-dark: #e8ecf2;
      --muted-light: #525c6b;
      --muted-dark: #9aa5b5;
      --border-light: #d5dce4;
      --border-dark: #2c3442;
      --accent-light: #0b57d0;
      --accent-dark: #7cb3ff;
      --accent-text-light: #ffffff;
      --accent-text-dark: #09182e;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface-alt: var(--surface-alt-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --border: var(--border-light);
      --accent: var(--accent-light);
      --accent-text: var(--accent-text-light);

      color-scheme: light dark;
      accent-color: var(--accent);
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface-alt: var(--surface-alt-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --border: var(--border-dark);
        --accent: var(--accent-dark);
        --accent-text: var(--accent-text-dark);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --accent-text: light-dark(var(--accent-text-light), var(--accent-text-dark));
      }
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      min-height: 100dvh;
      display: flex;
      justify-content: center;
    }

    .app {
      width: min(860px, 100%);
      min-height: 100dvh;
      display: flex;
      flex-direction: column;
      padding: 1rem;
      gap: 0.75rem;
    }

    header {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem 1rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
    }

    .brand h1 {
      margin: 0;
      font-size: 1.15rem;
      font-weight: 650;
    }

    .brand p {
      margin: 0.15rem 0 0;
      font-size: 0.85rem;
      color: var(--muted);
    }

    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      align-items: center;
    }

    .badge {
      font-size: 0.78rem;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text);
    }

    .suggestions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }

    .chip {
      font: inherit;
      font-size: 0.85rem;
      padding: 0.4rem 0.75rem;
      min-height: 36px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      cursor: pointer;
    }

    .chip:hover {
      border-color: var(--accent);
    }

    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      min-height: 0;
    }

    #chat-log {
      flex: 1;
      min-height: 320px;
      max-height: 62dvh;
      overflow-y: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
    }

    .msg {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      max-width: 88%;
    }

    .msg.user {
      align-self: flex-end;
    }

    .msg.assistant {
      align-self: flex-start;
    }

    .bubble {
      padding: 0.7rem 0.9rem;
      border-radius: 12px;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .msg.user .bubble {
      background: var(--accent);
      color: var(--accent-text);
    }

    .msg.assistant .bubble {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text);
    }

    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      font-size: 0.76rem;
      color: var(--muted);
    }

    .meta span {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.1rem 0.45rem;
    }

    form {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.75rem;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    .composer-row {
      display: flex;
      gap: 0.5rem;
      align-items: flex-end;
    }

    textarea {
      flex: 1;
      font: inherit;
      font-size: max(1rem, 1em);
      min-height: 48px;
      max-height: 140px;
      padding: 0.65rem 0.75rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      resize: vertical;
    }

    .actions {
      display: flex;
      gap: 0.45rem;
    }

    button {
      font: inherit;
      min-height: 48px;
      min-width: 48px;
      padding: 0 1rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      cursor: pointer;
    }

    button[type="submit"] {
      background: var(--accent);
      color: var(--accent-text);
      border-color: var(--accent);
      font-weight: 600;
    }

    button.secondary {
      background: var(--surface-alt);
      color: var(--text);
    }

    button:disabled {
      opacity: 0.6;
      cursor: wait;
    }

    :where(button, textarea):focus-visible {
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }

    .hint {
      font-size: 0.78rem;
      color: var(--muted);
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <h1>HardwareGPT</h1>
        <p>Safe, grounded Linux &amp; Windows hardware Q&amp;A assistant</p>
      </div>
      <div class="badges" aria-label="System status">
        <span class="badge" id="env-badge">Loading environment...</span>
        <span class="badge" id="inspection-badge">Inspection: ...</span>
        <span class="badge" id="llm-badge">LLM: ...</span>
      </div>
    </header>

    <div class="suggestions" aria-label="Quick questions">
      <button type="button" class="chip" data-q="How much RAM do I have?">RAM</button>
      <button type="button" class="chip" data-q="What CPU do I have?">CPU</button>
      <button type="button" class="chip" data-q="What about my GPU?">GPU</button>
      <button type="button" class="chip" data-q="How much storage do I have?">Storage</button>
      <button type="button" class="chip" data-q="Is my SSD NVMe?">NVMe / SATA</button>
      <button type="button" class="chip" data-q="Can I upgrade my RAM?">RAM Upgrade</button>
      <button type="button" class="chip" data-q="Give me a full system summary">System Summary</button>
    </div>

    <main>
      <div id="chat-log" role="log" aria-live="polite" aria-label="Conversation"></div>

      <form id="chat-form">
        <label for="chat-input" class="visually-hidden">Ask a hardware question</label>
        <div class="composer-row">
          <textarea
            id="chat-input"
            name="message"
            rows="1"
            placeholder="Ask about CPU, RAM, GPU, storage, motherboard, BIOS, or follow-ups..."
            aria-describedby="composer-hint"
            required
          ></textarea>
          <div class="actions">
            <button type="button" id="clear-btn" class="secondary">Clear</button>
            <button type="submit" id="send-btn">Send</button>
          </div>
        </div>
        <div id="composer-hint" class="hint">Press Enter to send, Shift+Enter for a new line. Follow-up questions use the current conversation topic.</div>
      </form>
    </main>
  </div>

  <script>
    const chatLog = document.getElementById('chat-log');
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const clearBtn = document.getElementById('clear-btn');
    const envBadge = document.getElementById('env-badge');
    const inspectionBadge = document.getElementById('inspection-badge');
    const llmBadge = document.getElementById('llm-badge');

    function appendMessage(role, text, meta) {
      const wrapper = document.createElement('div');
      wrapper.className = `msg ${role}`;

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = text;
      wrapper.appendChild(bubble);

      if (meta && role === 'assistant') {
        const metaRow = document.createElement('div');
        metaRow.className = 'meta';
        if (meta.tools_executed && meta.tools_executed.length) {
          const t = document.createElement('span');
          t.textContent = `Tools: ${meta.tools_executed.join(', ')}`;
          metaRow.appendChild(t);
        }
        if (meta.sources && meta.sources.length) {
          const s = document.createElement('span');
          s.textContent = `Source: ${meta.sources.join(', ')}`;
          metaRow.appendChild(s);
        }
        if (meta.answer_mode) {
          const m = document.createElement('span');
          m.textContent = `Mode: ${meta.answer_mode}`;
          metaRow.appendChild(m);
        }
        wrapper.appendChild(metaRow);
      }

      chatLog.appendChild(wrapper);
      chatLog.scrollTop = chatLog.scrollHeight;
    }

    async function loadStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        envBadge.textContent = data.environment;
        inspectionBadge.textContent = `Inspection: ${data.inspection}`;
        llmBadge.textContent = `LLM: ${data.llm}`;
        appendMessage(
          'assistant',
          `Ready on ${data.environment} (${data.llm}). Ask me about your CPU, RAM, GPU, storage, motherboard, BIOS, or follow-up questions.`
        );
      } catch (err) {
        envBadge.textContent = 'Status unavailable';
      }
    }

    async function askQuestion(question) {
      const trimmed = question.trim();
      if (!trimmed) return;
      appendMessage('user', trimmed);
      chatInput.value = '';
      sendBtn.disabled = true;
      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: trimmed }),
        });
        const data = await res.json();
        if (!res.ok) {
          appendMessage('assistant', data.error || 'Request failed.');
        } else {
          appendMessage('assistant', data.answer, data);
        }
      } catch (err) {
        appendMessage('assistant', 'Could not reach local HardwareGPT server.');
      } finally {
        sendBtn.disabled = false;
        chatInput.focus();
      }
    }

    chatForm.addEventListener('submit', (event) => {
      event.preventDefault();
      askQuestion(chatInput.value);
    });

    chatInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        chatForm.requestSubmit();
      }
    });

    clearBtn.addEventListener('click', async () => {
      await fetch('/api/reset', { method: 'POST' });
      chatLog.replaceChildren();
      appendMessage('assistant', 'Conversation context cleared.');
      chatInput.focus();
    });

    document.querySelectorAll('.chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        askQuestion(btn.dataset.q || '');
      });
    });

    loadStatus();
  </script>
</body>
</html>
"""


def _json_response(
    handler: BaseHTTPRequestHandler,
    status: HTTPStatus,
    payload: dict[str, Any],
) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class _HardwareHTTPServer(ThreadingHTTPServer):
    """HTTP server that avoids silent dual-binding on Windows."""

    allow_reuse_address = os.name != "nt"


def create_web_server(
    assistant: HardwareAssistant,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a local ThreadingHTTPServer serving the HardwareGPT web chatbot."""
    lock = threading.Lock()

    class HardwareHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                body = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline';",
                )
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/status":
                _json_response(
                    self,
                    HTTPStatus.OK,
                    {
                        "environment": assistant.env.environment_label,
                        "is_wsl2": assistant.env.is_wsl2,
                        "inspection": "Available"
                        if (assistant.env.is_linux or assistant.env.is_windows)
                        else "Unavailable",
                        "llm": assistant.llm_status,
                        "tools": list(assistant.registry.list_names()),
                    },
                )
                return

            _json_response(self, HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/reset":
                with lock:
                    assistant.reset_context()
                _json_response(self, HTTPStatus.OK, {"ok": True})
                return

            if self.path != "/api/chat":
                _json_response(self, HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                _json_response(self, HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
                return

            if content_length <= 0 or content_length > _MAX_REQUEST_BYTES:
                _json_response(
                    self,
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Request body missing or too large."},
                )
                return

            raw = self.rfile.read(content_length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                _json_response(self, HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
                return

            message = payload.get("message") if isinstance(payload, dict) else None
            if not isinstance(message, str) or not message.strip():
                _json_response(
                    self,
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Field 'message' must be a non-empty string."},
                )
                return

            with lock:
                response = assistant.ask(message)

            _json_response(
                self,
                HTTPStatus.OK,
                {
                    "answer": response.answer,
                    "tools_executed": list(response.tools_executed),
                    "sources": list(response.sources),
                    "answer_mode": response.answer_mode,
                    "environment": assistant.env.environment_label,
                },
            )

    return _HardwareHTTPServer((host, port), HardwareHTTPHandler)


def serve_web(
    assistant: HardwareAssistant,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> int:
    """Start the local web chatbot server until interrupted."""
    server = create_web_server(assistant, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"HardwareGPT Web UI running at http://{host}:{actual_port}")
    print(f"Environment: {assistant.env.environment_label} | LLM: {assistant.llm_status}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HardwareGPT Web UI.")
    finally:
        server.server_close()
    return 0
