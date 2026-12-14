# HardwareGPT — Safe Linux & Windows Hardware Q&A Assistant

HardwareGPT is a local, offline-first hardware Q&A assistant that answers natural-language questions about the machine it runs on—grounded strictly in real operating-system telemetry rather than guessed or memorized specifications.

It provides an interactive terminal CLI, a single-question CLI (`--ask`), and a dependency-free local web chatbot UI (`--web`), with optional support for **Google Gemini (`gemini-2.5-flash`)** and local **Ollama** models.

---

## 1. Problem Statement

Build a local chatbot for a Linux machine (developed on Windows 11 + Ubuntu WSL2 with Python 3.14) that:

1. Accepts natural-language hardware questions (e.g., *"How much RAM do I have?"*, *"Is my SSD NVMe?"*, *"Can I add more RAM, and how much?"*).
2. Determines what system information is required and invokes approved hardware-inspection tools.
3. Parses and normalises raw OS output into structured data.
4. Answers in plain language grounded strictly in collected facts—never inventing missing specs.
5. Handles conversational follow-ups (e.g., *"How many cores does it have?"*, *"And what about my GPU?"*).
6. Addresses five core engineering concerns:
   - **Safety:** Read-only, allowlisted tool execution with no arbitrary shell access.
   - **Permissions:** Graceful handling when root/elevated access is required (e.g., `dmidecode` SMBIOS tables).
   - **Accuracy:** Preventing LLM hallucinations and honestly saying when information cannot be determined.
   - **Portability:** Handling differences across Linux, WSL2 virtualized environments, missing utilities, and Windows hosts.
   - **Privacy:** Running 100% offline by default, supporting local models (Ollama), and limiting cloud LLM payloads to structured hardware fields when opted in.

---

## 2. What Needed to Be Solved

| Challenge | Why Naive LLM Chatbots Fail |
|---|---|
| **Untrusted tool execution** | Giving an LLM direct `bash`/`subprocess` access risks shell injection, destructive commands, and arbitrary path execution. |
| **Raw OS output noise** | Passing raw `/proc` or `dmidecode` dumps directly to a model causes misparsed units, skipped fields, and hallucinated defaults. |
| **Missing & privileged data** | Non-root Linux users cannot read `/dev/mem` (`dmidecode`), and WSL2 hides `/sys/class/dmi/id` (motherboard/BIOS) and physical storage buses (`NVMe` vs `SATA`). Replacing missing values with `0` or guessing misleads users. |
| **Unnecessary LLM reliance** | Calling an LLM for simple deterministic queries (*"What CPU do I have?"*) adds latency, cost, and failure modes when offline. |
| **Multi-turn context** | Follow-ups (*"Can I upgrade it?"*, *"How many cores does it have?"*) fail without topic tracking and cause redundant subprocess calls if results aren't cached per session. |
| **Environment differences** | Native Linux, Ubuntu WSL2 (`/dev/dxg`, `vgem`, virtual VHDX disks), and Windows 11 expose completely different hardware interfaces. |

---

## 3. Engineering Approach

HardwareGPT was built incrementally from the system layer upward—**hardware inspection and safety first, LLM last**:

1. **Zero Mandatory Runtime Dependencies (Stdlib-First):**
   Core inspection, schema validation, deterministic routing, CLI, web server (`ThreadingHTTPServer`), and even optional Gemini REST / Ollama HTTP clients run using Python's standard library (`>=3.12`, developed on Python `3.14.2`). No `pip install` is required for offline or `.env`-configured operation (`google-genai` and `pydantic` are optional extras, not required barriers).
2. **Defense-in-Depth Tool Boundary:**
   The LLM never runs shell commands. It can only propose tool calls from an explicit 8-tool `ToolRegistry`, and every call is schema-validated before invoking trusted Python functions.
3. **Prefer `/proc` and `/sys` Over Subprocesses:**
   Direct file reads (`/proc/cpuinfo`, `/proc/meminfo`, `/sys/class/drm`, `/sys/block`, `/sys/class/dmi/id`, `/etc/os-release`) are used first; external binaries (`lscpu`, `lspci`, `lsblk`, `free`, `dmidecode`, `nvidia-smi`) are used only when they add data unavailable from sysfs/procfs.
4. **Deterministic Routing Before LLM:**
   Common hardware questions map deterministically to tools via word-boundary regexes. The optional LLM is used only for unmatched natural-language tool selection or optional response polishing, and every LLM output is checked against structured evidence.
5. **Explicit Availability States Instead of Guessing:**
   Every hardware attribute is wrapped in a validated `HardwareField` carrying `value`, `unit`, `source`, `status`, and `error`—enforcing `value=None` whenever a field is `unavailable`, `permission_required`, `unsupported`, or `unknown`.

---

## 4. What Was Solved & How It Works

### End-to-End Architecture

```text
User Question (CLI or Web UI)
   │
   ▼
HardwareAssistant (assistant.py)
   ├─► Deterministic Router (_route_with_followup / route_question)
   │      └─ Resolves direct queries & follow-ups using active topic + session cache
   └─► Optional LLM Tool Selector (llm.py: select_tools_with_llm) [only if unmatched]
          │
          ▼
   ToolRegistry (tool_registry.py)
   ├─ Allowlist check (UnknownToolError on unknown/shell-like names)
   └─ Strict argument validation (ToolValidationError, additionalProperties: False)
          │
          ▼
   Normalisation Layer (hardware.py + schemas.py)
   ├─ Converts bytes -> GiB/GB, classifies NVMe/SATA/HDD/Virtual disks
   └─ Derives ram_upgradeable & upgrade headroom strictly from verified slot/capacity data
          │
          ▼
   OS Collectors (collectors.py / windows_collectors.py)
   ├─ Linux/WSL2: /proc, /sys, /etc, /dev/dxg + restricted runner (shell=False)
   └─ Windows 11: winreg, ctypes GlobalMemoryStatusEx + optional static CIM queries
          │
          ▼
   Grounded Answer (assistant.py / llm.py)
   ├─ Offline: Deterministic plain-language formatter with Source / Tools / Mode
   └─ Optional Gemini / Ollama: Grounded via SYSTEM_INSTRUCTION + validate_llm_answer()
```

### Key Implemented Solutions

- **Safe Subprocess Runner (`collectors.py`):**
  `run_restricted_command()` accepts only bare utility names in `ALLOWED_UTILITIES` (`lscpu`, `lspci`, `lsblk`, `free`, `dmidecode`, `nvidia-smi`), rejects paths (`/` or `\`), spaces, and null bytes, resolves binaries with `shutil.which()`, executes with `shell=False`, enforces a `5.0s` timeout and `256 KiB` output cap, never invokes `sudo`, and classifies permission denials as `permission_required`.
- **Validated Structured Schemas (`schemas.py` & `hardware.py`):**
  `HardwareField` enforces invariants via `__post_init__` (`available` fields cannot be `None`; `unavailable`, `permission_required`, `unsupported`, and `unknown` fields must have `value=None`). `hardware.py` derives GiB/GB values, `has_nvme` / `has_sata`, `ram_upgradeable`, and upgrade headroom (e.g., *"16.0 GiB installed in 1 of 2 slots. The board supports up to 64.0 GiB (up to 48.0 GiB additional, ~32.0 GiB per slot)."*).
- **Explicit Tool Registry (`tool_registry.py`):**
  Exposes 8 read-only tools: `get_cpu_info`, `get_memory_info`, `get_gpu_info`, `get_storage_info`, `get_motherboard_info`, `get_bios_info`, `get_os_info`, and `get_system_summary`. `execute_untrusted_call()` safely rejects non-mapping payloads, unknown tools, extra keys, and type mismatches.
- **WSL2, Native Linux & Windows Portability (`config.py`, `collectors.py`, `windows_collectors.py`):**
  - **Native Linux:** Inspects full `/proc`, `/sys`, `/sys/class/dmi/id`, and utilities; reports `permission_required` cleanly if `dmidecode` cannot read `/dev/mem`.
  - **Ubuntu WSL2:** Detects WSL2 via `/proc/version`, identifies `vgem` DRM + `/dev/dxg` paravirtualization, notes VM-scoped memory/CPU, and marks absent DMI/SMBIOS/physical disk transport as `virtualized` instead of guessing.
  - **Windows 11:** Inspects real CPU, RAM (`GlobalMemoryStatusEx`), GPU (`DisplayClass`), NVMe/SATA disks (`DiskEnum`), motherboard, and BIOS (`winreg:BIOS`) plus optional static CIM queries (`Win32_Processor`, `Win32_PhysicalMemory`, `Win32_VideoController`, `Get-PhysicalDisk`).
- **Follow-Up Handling (`assistant.py`):**
  Tracks `last_tool`, a bounded 12-message `history`, and a per-session `_tool_cache` so follow-ups like *"How many cores does it have?"* or *"Can I upgrade it?"* reuse existing inspection data while topic shifts like *"What about my GPU?"* collect the new domain.
- **Privacy & Anti-Hallucination (`llm.py`):**
  - Runs 100% offline by default (`HARDWAREGPT_LLM_PROVIDER=none`).
  - Supports local `OllamaProvider` (`localhost:11434`) and optional `GeminiProvider` (`gemini-2.5-flash` via `google-genai` or stdlib REST fallback).
  - Enforces `SYSTEM_INSTRUCTION` and `validate_llm_answer()` to block fabricated RAM slot counts, phantom GPUs, or invented motherboard/BIOS models when marked unavailable, falling back automatically to deterministic formatting.
- **CLI & Minimal Web Chatbot (`cli.py` & `web.py`):**
  Both terminal and web UIs display `Environment`, `Inspection`, `LLM` mode, and per-answer provenance (`Tools`, `Source`, `Mode`). The web UI follows modern web accessibility and security best practices (IME-safe Enter submit, automatic light/dark `color-scheme`, strict CSP, and `textContent` DOM rendering).

---

## 5. Project Structure

```text
HardwareGPT/
├── src/hardwaregpt/
│   ├── __init__.py            # Package version
│   ├── config.py              # AppConfig, .env loader, Linux/WSL2/Windows detection
│   ├── collectors.py          # Linux/WSL2 collectors & run_restricted_command()
│   ├── windows_collectors.py  # Native Windows winreg/ctypes & static CIM collectors
│   ├── schemas.py             # AvailabilityStatus, HardwareField validation, JSON helpers
│   ├── hardware.py            # Normalisation, unit conversions, derived fields
│   ├── tool_registry.py       # Allowlisted 8-tool registry & argument validation
│   ├── assistant.py           # Deterministic router, follow-ups, cache, grounded answers
│   ├── llm.py                 # Optional Gemini & Ollama providers + evidence validator
│   ├── cli.py                 # Interactive terminal REPL, --ask, and --web launcher
│   ├── web.py                 # Dependency-free HTTP server & accessible web chat UI
│   └── main.py                # Entry point (`python -m hardwaregpt.main`)
├── tests/
│   ├── test_config.py         # Environment detection & .env loading tests
│   ├── test_collectors.py     # Restricted runner & Linux/WSL2 collector tests
│   ├── test_hardware.py       # Schema invariants & normalisation tests
│   ├── test_tools.py          # Registry allowlist & schema validation tests
│   ├── test_assistant.py      # Routing, upgrade headroom, follow-up & cache tests
│   ├── test_llm.py            # Gemini/Ollama providers, fallback & hallucination guard tests
│   ├── test_security.py       # Shell injection, timeout, output cap & CLI integration tests
│   ├── test_web.py            # Local web server & /api/chat integration tests
│   └── test_windows.py        # Windows PnP disk & CIM collector tests
├── docs/
│   ├── architecture.md        # System architecture & availability states
│   └── security.md            # Trust boundaries, command rules & privacy model
├── .env.example               # Optional Gemini / Ollama configuration template
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## 6. Setup & Running Instructions

### Prerequisites

- **Python 3.12+** (developed and verified on **Python 3.14.2** and **Ubuntu 24.04.5 LTS WSL2**).
- No third-party Python packages are required for offline inspection, CLI, web UI, Gemini REST mode, or Ollama mode.

---

### Option A: Ubuntu / Ubuntu WSL2 Setup

1. *(If on Windows 11 without Ubuntu WSL2 yet)* Install Ubuntu 24.04 in WSL2 from PowerShell:
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
2. Open the **Ubuntu** terminal and navigate to the project directory:
   ```bash
   cd /mnt/c/Users/lohit/Downloads/Projects/Asma.ai/Problem-2
   ```
3. *(Optional)* Create a virtual environment and install editable package metadata:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```
   *(Or run directly without creating a venv using `PYTHONPATH=src python3 ...`.)*
4. Run HardwareGPT:
   ```bash
   # Interactive terminal chatbot:
   PYTHONPATH=src python3 -m hardwaregpt.main

   # Minimal web chatbot UI (open http://127.0.0.1:8000 in your browser):
   PYTHONPATH=src python3 -m hardwaregpt.main --web

   # Custom port:
   PYTHONPATH=src python3 -m hardwaregpt.main --web --port 8001

   # Single-question mode:
   PYTHONPATH=src python3 -m hardwaregpt.main --ask "How much RAM do I have?"
   ```

---

### Option B: Windows 11 Setup

From PowerShell in `c:\Users\lohit\Downloads\Projects\Asma.ai\Problem-2`:

1. Create a virtual environment using Python 3.14 (avoiding the Windows Store `python` stub if present):
   ```powershell
   & "C:\Users\lohit\AppData\Local\Python\bin\python.exe" -m venv .venv
   ```
2. Run HardwareGPT:
   ```powershell
   $env:PYTHONPATH = "src"

   # Interactive terminal chatbot:
   .\.venv\Scripts\python.exe -m hardwaregpt.main

   # Minimal web chatbot UI (open http://127.0.0.1:8000 in your browser):
   .\.venv\Scripts\python.exe -m hardwaregpt.main --web

   # Single-question mode:
   .\.venv\Scripts\python.exe -m hardwaregpt.main --ask "What CPU do I have?"
   ```
   *(Note: On Windows, `web.py` sets `allow_reuse_address = False` so you get an immediate error if a port is already occupied by an older instance.)*

---

### Option C: Enabling Optional AI Models (`.env`)

HardwareGPT loads `.env` automatically from the current directory (or repository root) at startup. Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

#### 1. Google Gemini (`gemini-2.5-flash`)
Edit `.env`:
```dotenv
HARDWAREGPT_LLM_PROVIDER=gemini
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```
- Works immediately with zero extra packages via built-in standard-library HTTPS (`v1beta/models/gemini-2.5-flash:generateContent`), or with `pip install -e ".[gemini]"` (`google-genai`).
- Keep `.env` private (it is excluded in `.gitignore`).

#### 2. Local Ollama (100% Private / Local LLM)
1. Install and start [Ollama](https://ollama.com/) locally and pull a model (e.g., `ollama pull llama3.2`).
2. Edit `.env`:
   ```dotenv
   HARDWAREGPT_LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.2
   ```
   No external Python packages are required.

#### 3. Force Offline Mode
Set `HARDWAREGPT_LLM_PROVIDER=none` in `.env` (or pass `--provider none` on the CLI).

---

## 7. Running the Test Suite

All **53** unit, security, and integration tests run offline using deterministic Linux/WSL2/Windows fixtures and mocked utilities:

**On Ubuntu / WSL2:**
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

**On Windows PowerShell:**
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 8. Example Questions & Interactive Commands

Try asking:
- `How much RAM do I have?`
- `How much memory is currently available?`
- `Can I add more RAM, and how much?` / `Can I upgrade it?`
- `How many RAM slots are occupied?`
- `What CPU do I have?` -> follow-up: `How many cores does it have?`
- `What GPU is detected?` / `What about my GPU?`
- `What storage devices are installed?` / `Is my SSD NVMe?`
- `What motherboard model is detected?`
- `What BIOS version is installed?`
- `Give me a full system summary`

Terminal REPL commands: `clear` / `reset` (clears conversation context and cached tool results), `exit` / `quit`.

For deeper technical details, see [Architecture](docs/architecture.md) and [Security & Privacy](docs/security.md).
