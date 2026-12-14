# HardwareGPT Security Model

HardwareGPT treats both user prompts and LLM outputs as untrusted inputs. Only the Python application's `ToolRegistry` and `collectors.py` control what system data is read and which binaries may run.

## Trust Boundaries

1. **No LLM Shell Access**: The LLM never executes shell commands, never chooses executable paths, and never receives raw command execution primitives.
2. **Registry-Owned Permissions (`tool_registry.py`)**:
   - Only 8 explicitly registered read-only tools exist (`get_cpu_info`, `get_memory_info`, `get_gpu_info`, `get_storage_info`, `get_motherboard_info`, `get_bios_info`, `get_os_info`, `get_system_summary`).
   - Unknown or shell-like names (`bash`, `sudo`, `rm`, `get_cpu_info; id`) raise `UnknownToolError`.
   - Arguments are validated against strict parameter schemas (`additionalProperties: False`, exact type checks distinguishing `bool` from `int`, null-byte rejection, 256-character cap).
   - `execute_untrusted_call()` catches invalid payloads safely and returns structured rejection errors.

## Restricted Command Execution (`collectors.py`)

`run_restricted_command()` enforces defense-in-depth for external utilities:

- **Direct File Reads Preferred**: Reads `/proc`, `/sys`, and `/etc` via Python `pathlib` before invoking external binaries.
- **Explicit Allowlist**: Only bare utility names in `ALLOWED_UTILITIES` (`lscpu`, `lspci`, `lsblk`, `free`, `dmidecode`, `nvidia-smi`) are accepted. Path-qualified names (`/usr/bin/...`, `../...`) and spaces are rejected.
- **No Shell Interpolation**: Always calls `subprocess.run([resolved_path, *args], shell=False, ...)`. User input is never interpolated into arguments.
- **Trusted Resolution**: Resolves executables via `shutil.which()`. Missing utilities cleanly return `status="unsupported"`.
- **Resource Limits**:
  - Execution timeout: `5.0s` default (`AppConfig.command_timeout_seconds`).
  - Output cap: `256 KiB` default (`AppConfig.max_output_bytes`), setting `truncated=True` if exceeded.
- **Unprivileged Operation**: Never invokes `sudo`, never prompts for or stores passwords, and classifies `/dev/mem` or sysfs `PermissionError` as `permission_required`.

## Grounding & Anti-Hallucination Controls

- **Validated Structured Records**: Raw command output is never sent to the LLM. Only validated `HardwareField` JSON objects (`value`, `unit`, `source`, `status`, `error`) are passed.
- **Schema Invariants (`schemas.py`)**: `HardwareField` enforces `value=None` for `unavailable`, `permission_required`, `unsupported`, and `unknown` states, and forbids `value=None` when `status="available"`.
- **Grounded System Prompt & Evidence Check (`llm.py`)**:
  - Enforces `SYSTEM_INSTRUCTION` forbidding inferred or invented hardware specs.
  - `validate_llm_answer()` checks responses against the structured evidence (e.g., rejecting fabricated RAM slot counts, GPU names when `gpu_count == 0`, or motherboard/BIOS claims when DMI fields are unavailable) and falls back to deterministic formatting if validation fails.

## Privacy & Data Egress

- **Offline Mode (Default when unconfigured)**: Zero network requests; all inspection and formatting stay 100% on the local machine.
- **Local LLM (`Ollama`)**: Sends structured hardware JSON only to your local Ollama endpoint (`http://localhost:11434` by default); no data leaves the machine.
- **Cloud LLM (`Gemini`)**: Activated only when `GEMINI_API_KEY` is configured. Sends only the user's question, recent chat turns, tool descriptions, and validated `HardwareField` JSON (never raw `/proc` dumps, `dmidecode` serial numbers, or credentials).
