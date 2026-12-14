# HardwareGPT Architecture

HardwareGPT is a modular, offline-first Linux hardware Q&A assistant. It separates untrusted natural-language interpretation from trusted system inspection and enforces structured validation between data collection and answer generation.

## Data Flow

```text
User Question
   │
   ▼
HardwareAssistant (assistant.py)
   ├─► Deterministic Router (_route_with_followup / route_question)
   │      └─ matches common CPU, RAM, GPU, storage, motherboard, BIOS, OS queries
   └─► Optional LLM Selector (llm.py: select_tools_with_llm) [only if unmatched]
          │
          ▼
   ToolRegistry (tool_registry.py)
   ├─ validates tool name against allowlist (UnknownToolError)
   └─ validates argument schema (ToolValidationError)
          │
          ▼
   Normalisation Layer (hardware.py + schemas.py)
   ├─ converts raw readings into HardwareField(value, source, status, unit, error)
   └─ derives GiB/GB units, NVMe/SATA media types, and ram_upgradeable
          │
          ▼
   Low-Level Collectors (collectors.py)
   ├─ direct reads: /proc/cpuinfo, /proc/meminfo, /proc/version,
   │                /sys/class/drm, /sys/block, /sys/class/dmi/id, /etc/os-release
   └─ restricted commands (shell=False): lscpu, lspci, lsblk, free, dmidecode, nvidia-smi
          │
          ▼
   Grounded Response (assistant.py / llm.py)
   ├─ offline: format_grounded_answer() -> Direct system inspection / Derived calculation
   └─ optional LLM: answer_with_llm() + validate_llm_answer() -> LLM interpretation
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Runtime settings (`AppConfig`), `.env` loading, root path injection, and `detect_environment()` for Linux/WSL2/Windows checks. |
| `collectors.py` | Restricted subprocess runner (`run_restricted_command()`) and low-level `/proc`, `/sys`, `/etc`, and utility collectors. |
| `windows_collectors.py` | Read-only native Windows collectors via `winreg`, `ctypes`, and optional static CIM queries. |
| `schemas.py` | `AvailabilityStatus`, validated `HardwareField` invariants, structured domain dataclasses, and JSON serialization. |
| `hardware.py` | Unit normalisation (`bytes` -> `GiB`/`GB`), media classification (`NVMe SSD`, `SATA SSD`, `HDD`), `ram_upgradeable` derivation, and `inspect_*` orchestrators. |
| `tool_registry.py` | Explicit 8-tool allowlist (`ToolRegistry`), JSON-schema argument validation, and untrusted tool-call dispatch. |
| `assistant.py` | Deterministic question routing, follow-up topic tracking, per-session result cache, and grounded plain-language answer formatting. |
| `llm.py` | Optional `GeminiProvider` and `OllamaProvider` integrations, grounded `SYSTEM_INSTRUCTION`, and `validate_llm_answer()` evidence checking. |
| `cli.py` / `main.py` | Terminal banner, `--ask`, `--web`, and interactive REPL displaying `Source`, `Tools`, and `Mode`. |
| `web.py` | Minimal, dependency-free local HTTP server and accessible HTML/JS chatbot UI (`ThreadingHTTPServer`). |

## Structured Availability States

Every collected attribute is wrapped in `HardwareField`, preserving `value`, `unit`, `source`, `status`, and `error`:

- `available`: Validated non-`None` measurement from an accessible source.
- `unavailable`: Source missing or field absent (`value=None`).
- `permission_required`: Source requires elevated privileges (e.g., `dmidecode` `/dev/mem` access or root-only DMI sysfs files; `value=None`).
- `unsupported`: Utility not installed or feature unsupported on the current OS (`value=None`).
- `virtualized`: Hypervisor/WSL2 environment hides physical hardware (e.g., `/sys/class/dmi/id` absent in WSL2) or exposes a virtual device (`/dev/dxg`).
- `unknown`: Source returned ambiguous or unclassified data (`value=None`).

Missing values are never replaced with `0` or fabricated defaults.

## Follow-up Context

`HardwareAssistant` maintains a lightweight session state without an external memory store:
- `last_tool`: Tracks the active hardware domain for pronoun/elliptic follow-ups (`"How many cores does it have?"`, `"Can I upgrade it?"`).
- `_tool_cache`: Reuses already-collected results on the same topic so utilities are not re-executed unnecessarily; new topics trigger fresh collection, and `clear`/`reset` clears session state.
- `history`: Bounded 12-message turn history passed to the optional LLM when configured.

## WSL2 and Linux Portability

When running on WSL2 (`microsoft` + `wsl2` in `/proc/version` or kernel release):
- `/proc/cpuinfo` and `/proc/meminfo` reflect the WSL2 VM allocation rather than full physical host RAM or motherboard limits.
- `/sys/class/dmi/id` is absent, so motherboard, BIOS, and SMBIOS RAM-slot counts are marked `virtualized` rather than guessed.
- GPU visibility uses `/sys/class/drm`, `/dev/dxg` paravirtualization, and `nvidia-smi` when installed.
