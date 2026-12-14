"""Runtime configuration and Linux/WSL2 environment inspection."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_COMMAND_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_OUTPUT_BYTES = 262_144  # 256 KiB
INSPECTION_UTILITIES = ("lscpu", "lspci", "lsblk", "free", "dmidecode")


@dataclass(frozen=True)
class AppConfig:
    """Application configuration with safe execution limits and root paths."""

    proc_root: Path = Path("/proc")
    sys_root: Path = Path("/sys")
    etc_root: Path = Path("/etc")
    dev_root: Path = Path("/dev")
    command_timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    llm_provider: str = "none"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"


@dataclass(frozen=True)
class EnvironmentInfo:
    """Detected host environment capabilities and WSL2 status."""

    system: str
    release: str
    machine: str
    python_version: str
    is_linux: bool
    is_wsl2: bool
    os_name: str
    is_root: bool
    available_sources: dict[str, bool] = field(default_factory=dict)
    available_utilities: dict[str, str | None] = field(default_factory=dict)

    @property
    def is_windows(self) -> bool:
        return self.system.lower() == "windows"

    @property
    def environment_label(self) -> str:
        """Human-readable environment label for CLI display."""
        if self.is_wsl2:
            return f"{self.os_name} / WSL2"
        return self.os_name


def _read_text_safe(path: Path) -> str | None:
    """Read UTF-8 text from a file if accessible, otherwise return None."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _parse_os_release_name(content: str | None, fallback: str) -> str:
    """Extract PRETTY_NAME or NAME from /etc/os-release content."""
    if not content:
        return fallback
    values: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values.get("PRETTY_NAME") or values.get("NAME") or fallback


def _detect_wsl2(proc_version: str | None, release: str) -> bool:
    """Determine whether the kernel is Microsoft WSL2."""
    combined = f"{proc_version or ''} {release}".lower()
    return "microsoft" in combined and "wsl2" in combined


def detect_environment(
    config: AppConfig | None = None,
    *,
    system_override: str | None = None,
    release_override: str | None = None,
) -> EnvironmentInfo:
    """Inspect the runtime OS, WSL2 status, and available hardware sources."""
    cfg = config or AppConfig()
    system = system_override or platform.system()
    release = release_override or platform.release()
    is_linux = system.lower() == "linux"

    proc_version = _read_text_safe(cfg.proc_root / "version") if is_linux else None
    os_release = _read_text_safe(cfg.etc_root / "os-release") if is_linux else None

    is_wsl2 = is_linux and _detect_wsl2(proc_version, release)
    fallback_os = f"{system} {release}".strip()
    os_name = _parse_os_release_name(os_release, fallback_os) if is_linux else fallback_os

    geteuid = getattr(os, "geteuid", None)
    is_root = bool(is_linux and callable(geteuid) and geteuid() == 0)

    source_paths = {
        "/proc/cpuinfo": cfg.proc_root / "cpuinfo",
        "/proc/meminfo": cfg.proc_root / "meminfo",
        "/sys/class/drm": cfg.sys_root / "class" / "drm",
        "/sys/block": cfg.sys_root / "block",
        "/sys/class/dmi/id": cfg.sys_root / "class" / "dmi" / "id",
        "/etc/os-release": cfg.etc_root / "os-release",
    }
    available_sources = {
        label: (is_linux and path.exists()) for label, path in source_paths.items()
    }
    available_utilities = {
        name: (shutil.which(name) if is_linux else None) for name in INSPECTION_UTILITIES
    }

    return EnvironmentInfo(
        system=system,
        release=release,
        machine=platform.machine(),
        python_version=platform.python_version(),
        is_linux=is_linux,
        is_wsl2=is_wsl2,
        os_name=os_name,
        is_root=is_root,
        available_sources=available_sources,
        available_utilities=available_utilities,
    )


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a .env file without external packages."""
    content = _read_text_safe(path)
    if not content:
        return {}
    parsed: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def load_config(env_file: Path | None = None) -> AppConfig:
    """Load application configuration from environment variables and optional .env file."""
    if env_file is not None:
        dotenv_path = env_file
    else:
        cwd_env = Path.cwd() / ".env"
        repo_env = Path(__file__).resolve().parents[2] / ".env"
        dotenv_path = cwd_env if cwd_env.is_file() else repo_env
    dotenv_vars = _parse_dotenv(dotenv_path) if dotenv_path.is_file() else {}

    def get_setting(name: str, default: str = "") -> str:
        if name in os.environ:
            return os.environ[name]
        return dotenv_vars.get(name, default)

    gemini_key = get_setting("GEMINI_API_KEY").strip() or None
    explicit_provider = get_setting("HARDWAREGPT_LLM_PROVIDER").strip().lower()
    if explicit_provider:
        provider = explicit_provider
    elif gemini_key:
        provider = "gemini"
    else:
        provider = "none"

    return AppConfig(
        llm_provider=provider,
        gemini_api_key=gemini_key,
        gemini_model=get_setting("GEMINI_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash",
        ollama_base_url=get_setting("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        or "http://localhost:11434",
        ollama_model=get_setting("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2",
    )
