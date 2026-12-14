"""Safe low-level hardware collectors for Linux and WSL2."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from hardwaregpt.config import AppConfig, EnvironmentInfo, detect_environment

ALLOWED_UTILITIES = frozenset(
    {"lscpu", "lspci", "lsblk", "free", "dmidecode", "nvidia-smi"}
)

_PCI_VENDORS = {
    "0x10de": "NVIDIA",
    "0x1002": "AMD",
    "0x8086": "Intel",
    "0x1414": "Microsoft",
    "0x15ad": "VMware",
    "0x1af4": "Red Hat / Virtio",
    "0x1234": "QEMU",
}

_PERMISSION_MARKERS = (
    "permission denied",
    "operation not permitted",
    "you must be root",
    "are you root",
    "/dev/mem: permission",
    "eacces",
)


@dataclass(frozen=True)
class CommandResult:
    """Result of executing a restricted external inspection utility."""

    executable: str
    args: tuple[str, ...]
    status: str  # "ok" | "unsupported" | "permission_required" | "timeout" | "error"
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    error: str | None = None


CommandRunner = Callable[[str, Sequence[str]], CommandResult]


@dataclass(frozen=True)
class FileReadResult:
    """Result of reading a sysfs/procfs/etc file with explicit access status."""

    path: str
    status: str  # "ok" | "missing" | "permission_required" | "error"
    content: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class CollectorNote:
    """Diagnostic or limitation recorded during collection."""

    source: str
    status: str
    message: str


@dataclass(frozen=True)
class CPUCollectorData:
    """Collected CPU facts from /proc/cpuinfo and optional lscpu."""

    model_name: str | None = None
    vendor_id: str | None = None
    architecture: str | None = None
    logical_processors: int | None = None
    physical_cores: int | None = None
    sockets: int | None = None
    threads_per_core: int | None = None
    cores_per_socket: int | None = None
    current_mhz: float | None = None
    min_mhz: float | None = None
    max_mhz: float | None = None
    virtualization: str | None = None
    hypervisor_vendor: str | None = None
    hypervisor_detected: bool = False
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


@dataclass(frozen=True)
class MemorySlotData:
    """Single SMBIOS memory slot entry from dmidecode."""

    locator: str | None = None
    size_bytes: int | None = None
    memory_type: str | None = None
    speed_mts: int | None = None
    manufacturer: str | None = None
    populated: bool = False


@dataclass(frozen=True)
class MemoryCollectorData:
    """Collected RAM facts from /proc/meminfo, free, and optional dmidecode."""

    total_bytes: int | None = None
    available_bytes: int | None = None
    free_bytes: int | None = None
    buffers_bytes: int | None = None
    cached_bytes: int | None = None
    swap_total_bytes: int | None = None
    swap_free_bytes: int | None = None
    total_slots: int | None = None
    occupied_slots: int | None = None
    max_capacity_bytes: int | None = None
    slots: tuple[MemorySlotData, ...] = ()
    dmidecode_status: str = "unknown"
    dmidecode_error: str | None = None
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


@dataclass(frozen=True)
class GPUDeviceData:
    """Single detected GPU/display adapter."""

    name: str | None = None
    vendor: str | None = None
    vendor_id: str | None = None
    device_id: str | None = None
    driver: str | None = None
    pci_slot: str | None = None
    drm_card: str | None = None
    vram_bytes: int | None = None
    driver_version: str | None = None
    is_virtual: bool = False
    source: str = ""


@dataclass(frozen=True)
class GPUCollectorData:
    """Collected GPU facts from /sys/class/drm, lspci, /dev/dxg, and nvidia-smi."""

    devices: tuple[GPUDeviceData, ...] = ()
    wsl_dxg_present: bool = False
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


@dataclass(frozen=True)
class StorageDeviceData:
    """Single detected physical/virtual block storage device."""

    name: str
    device_type: str | None = None
    size_bytes: int | None = None
    transport: str | None = None
    rotational: bool | None = None
    model: str | None = None
    vendor: str | None = None
    is_virtual: bool = False
    source: str = ""


@dataclass(frozen=True)
class StorageCollectorData:
    """Collected storage devices from /sys/block and optional lsblk."""

    devices: tuple[StorageDeviceData, ...] = ()
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


@dataclass(frozen=True)
class DMIFieldReading:
    """Single DMI/SMBIOS field reading preserving permission/availability state."""

    value: str | None
    source: str
    status: str  # "available" | "unavailable" | "permission_required" | "virtualized"
    error: str | None = None


@dataclass(frozen=True)
class DMICollectorData:
    """Collected motherboard and BIOS metadata from /sys/class/dmi/id."""

    board_vendor: DMIFieldReading
    board_name: DMIFieldReading
    board_version: DMIFieldReading
    sys_vendor: DMIFieldReading
    product_name: DMIFieldReading
    bios_vendor: DMIFieldReading
    bios_version: DMIFieldReading
    bios_date: DMIFieldReading
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


@dataclass(frozen=True)
class OSCollectorData:
    """Collected operating system and kernel details."""

    os_name: str | None = None
    os_id: str | None = None
    os_version: str | None = None
    kernel_name: str | None = None
    kernel_release: str | None = None
    kernel_version: str | None = None
    architecture: str | None = None
    hostname: str | None = None
    is_wsl2: bool = False
    sources: tuple[str, ...] = ()
    notes: tuple[CollectorNote, ...] = ()


def run_restricted_command(
    executable: str,
    args: Sequence[str] = (),
    *,
    config: AppConfig | None = None,
    which_func: Callable[[str], str | None] = shutil.which,
) -> CommandResult:
    """Execute an allowlisted utility safely without shell interpolation."""
    cfg = config or AppConfig()
    arg_tuple = tuple(args)

    if not executable or "/" in executable or "\\" in executable or executable.strip() != executable:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="unsupported",
            error=f"Invalid executable name: {executable!r}",
        )

    if executable not in ALLOWED_UTILITIES:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="unsupported",
            error=f"Executable {executable!r} is not in the approved allowlist.",
        )

    for arg in arg_tuple:
        if not isinstance(arg, str) or "\x00" in arg:
            return CommandResult(
                executable=executable,
                args=arg_tuple,
                status="error",
                error="Invalid command argument.",
            )

    resolved = which_func(executable)
    if not resolved:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="unsupported",
            error=f"Utility {executable!r} is not installed.",
        )

    try:
        completed = subprocess.run(
            [resolved, *arg_tuple],
            shell=False,
            capture_output=True,
            text=False,
            timeout=cfg.command_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="timeout",
            error=f"Command {executable!r} timed out after {cfg.command_timeout_seconds}s.",
        )
    except PermissionError as exc:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="permission_required",
            error=str(exc),
        )
    except FileNotFoundError as exc:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="unsupported",
            error=str(exc),
        )
    except OSError as exc:
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="error",
            error=str(exc),
        )

    limit = max(1, cfg.max_output_bytes)
    raw_out = completed.stdout or b""
    raw_err = completed.stderr or b""
    truncated = len(raw_out) > limit or len(raw_err) > limit
    stdout = raw_out[:limit].decode("utf-8", errors="replace")
    stderr = raw_err[:limit].decode("utf-8", errors="replace")

    if completed.returncode != 0:
        combined_err = f"{stderr}\n{stdout}".lower()
        if any(marker in combined_err for marker in _PERMISSION_MARKERS):
            return CommandResult(
                executable=executable,
                args=arg_tuple,
                status="permission_required",
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                truncated=truncated,
                error=stderr.strip() or f"{executable} requires elevated permissions.",
            )
        return CommandResult(
            executable=executable,
            args=arg_tuple,
            status="error",
            returncode=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            truncated=truncated,
            error=stderr.strip() or f"{executable} exited with status {completed.returncode}.",
        )

    return CommandResult(
        executable=executable,
        args=arg_tuple,
        status="ok",
        returncode=0,
        stdout=stdout,
        stderr=stderr,
        truncated=truncated,
    )


def _read_file(path: Path) -> FileReadResult:
    """Read a text file while preserving missing vs permission-denied states."""
    path_str = str(path)
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return FileReadResult(path=path_str, status="ok", content=content)
    except FileNotFoundError as exc:
        return FileReadResult(path=path_str, status="missing", error=str(exc))
    except PermissionError as exc:
        return FileReadResult(path=path_str, status="permission_required", error=str(exc))
    except OSError as exc:
        return FileReadResult(path=path_str, status="error", error=str(exc))


def _default_runner(cfg: AppConfig) -> CommandRunner:
    return lambda exe, args: run_restricted_command(exe, args, config=cfg)


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_cpuinfo(text: str) -> dict[str, object]:
    """Parse /proc/cpuinfo key-value blocks."""
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = {}
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            current[key.strip().lower()] = val.strip()
    if current:
        blocks.append(current)

    if not blocks:
        return {}

    first = blocks[0]
    logical_processors = sum(1 for blk in blocks if "processor" in blk) or len(blocks)
    core_pairs = {
        (blk.get("physical id", "0"), blk["core id"])
        for blk in blocks
        if "core id" in blk
    }
    physical_ids = {blk["physical id"] for blk in blocks if "physical id" in blk}
    mhz_values = [
        val
        for blk in blocks
        if (val := _parse_float(blk.get("cpu mhz"))) is not None
    ]
    flags_text = first.get("flags") or first.get("features") or ""
    hypervisor_detected = "hypervisor" in flags_text.split()

    physical_cores: int | None = len(core_pairs) if core_pairs else None
    if physical_cores is None and (parsed := _parse_int(first.get("cpu cores"))):
        sockets = len(physical_ids) if physical_ids else 1
        physical_cores = parsed * sockets

    return {
        "model_name": first.get("model name") or first.get("hardware") or first.get("cpu model"),
        "vendor_id": first.get("vendor_id"),
        "logical_processors": logical_processors,
        "physical_cores": physical_cores,
        "sockets": len(physical_ids) if physical_ids else None,
        "current_mhz": round(sum(mhz_values) / len(mhz_values), 2) if mhz_values else None,
        "hypervisor_detected": hypervisor_detected,
    }


def _parse_lscpu_json(stdout: str) -> dict[str, object]:
    """Parse `lscpu -J` output into normalized CPU attributes."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return {}
    entries = payload.get("lscpu")
    if not isinstance(entries, list):
        return {}

    fields: dict[str, str] = {}
    for item in entries:
        if isinstance(item, dict) and "field" in item and "data" in item:
            key = str(item["field"]).rstrip(":").strip().lower()
            fields[key] = str(item["data"]).strip()

    sockets = _parse_int(fields.get("socket(s)"))
    cores_per_socket = _parse_int(fields.get("core(s) per socket"))
    threads_per_core = _parse_int(fields.get("thread(s) per core"))
    logical_cpus = _parse_int(fields.get("cpu(s)"))
    physical_cores = (
        sockets * cores_per_socket
        if sockets is not None and cores_per_socket is not None
        else None
    )

    return {
        "architecture": fields.get("architecture"),
        "model_name": fields.get("model name"),
        "vendor_id": fields.get("vendor id"),
        "logical_processors": logical_cpus,
        "physical_cores": physical_cores,
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": threads_per_core,
        "min_mhz": _parse_float(fields.get("cpu min mhz")),
        "max_mhz": _parse_float(fields.get("cpu max mhz")),
        "virtualization": fields.get("virtualization"),
        "hypervisor_vendor": fields.get("hypervisor vendor"),
    }


def collect_cpu(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> CPUCollectorData:
    """Collect CPU information from /proc/cpuinfo and optional lscpu."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_cpu

        return collect_windows_cpu(cfg)
    if not environment.is_linux:
        return CPUCollectorData(
            notes=(
                CollectorNote(
                    source="/proc/cpuinfo",
                    status="unavailable",
                    message=f"Linux CPU inspection is unavailable on {environment.system}.",
                ),
            )
        )

    cmd_runner = runner or _default_runner(cfg)
    sources: list[str] = []
    notes: list[CollectorNote] = []

    cpuinfo_res = _read_file(cfg.proc_root / "cpuinfo")
    parsed_cpuinfo: dict[str, object] = {}
    if cpuinfo_res.status == "ok" and cpuinfo_res.content is not None:
        sources.append("/proc/cpuinfo")
        parsed_cpuinfo = _parse_cpuinfo(cpuinfo_res.content)
    else:
        notes.append(
            CollectorNote(
                source="/proc/cpuinfo",
                status="permission_required" if cpuinfo_res.status == "permission_required" else "unavailable",
                message=cpuinfo_res.error or "Could not read /proc/cpuinfo.",
            )
        )

    lscpu_res = cmd_runner("lscpu", ("-J",))
    parsed_lscpu: dict[str, object] = {}
    if lscpu_res.status == "ok":
        parsed_lscpu = _parse_lscpu_json(lscpu_res.stdout)
        if parsed_lscpu:
            sources.append("lscpu")
    elif lscpu_res.status != "unsupported":
        notes.append(
            CollectorNote(
                source="lscpu",
                status=lscpu_res.status,
                message=lscpu_res.error or "lscpu execution failed.",
            )
        )

    hypervisor_vendor = parsed_lscpu.get("hypervisor_vendor")  # type: ignore[assignment]
    hypervisor_detected = bool(
        parsed_cpuinfo.get("hypervisor_detected") or hypervisor_vendor or environment.is_wsl2
    )

    return CPUCollectorData(
        model_name=parsed_lscpu.get("model_name") or parsed_cpuinfo.get("model_name"),  # type: ignore[arg-type]
        vendor_id=parsed_lscpu.get("vendor_id") or parsed_cpuinfo.get("vendor_id"),  # type: ignore[arg-type]
        architecture=parsed_lscpu.get("architecture") or environment.machine or None,  # type: ignore[arg-type]
        logical_processors=parsed_lscpu.get("logical_processors") or parsed_cpuinfo.get("logical_processors"),  # type: ignore[arg-type]
        physical_cores=parsed_lscpu.get("physical_cores") or parsed_cpuinfo.get("physical_cores"),  # type: ignore[arg-type]
        sockets=parsed_lscpu.get("sockets") or parsed_cpuinfo.get("sockets"),  # type: ignore[arg-type]
        threads_per_core=parsed_lscpu.get("threads_per_core"),  # type: ignore[arg-type]
        cores_per_socket=parsed_lscpu.get("cores_per_socket"),  # type: ignore[arg-type]
        current_mhz=parsed_cpuinfo.get("current_mhz"),  # type: ignore[arg-type]
        min_mhz=parsed_lscpu.get("min_mhz"),  # type: ignore[arg-type]
        max_mhz=parsed_lscpu.get("max_mhz"),  # type: ignore[arg-type]
        virtualization=parsed_lscpu.get("virtualization"),  # type: ignore[arg-type]
        hypervisor_vendor=hypervisor_vendor,
        hypervisor_detected=hypervisor_detected,
        sources=tuple(sources),
        notes=tuple(notes),
    )


def _parse_meminfo(text: str) -> dict[str, int]:
    """Parse /proc/meminfo lines into bytes keyed by field name."""
    result: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        amount = _parse_int(parts[0])
        if amount is None:
            continue
        unit = parts[1].lower() if len(parts) > 1 else ""
        multiplier = 1024 if unit == "kb" else 1
        result[key.strip()] = amount * multiplier
    return result


def _parse_size_to_bytes(text: str) -> int | None:
    """Convert size strings such as '16 GB', '8192 MB', '64 GiB' into bytes."""
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]i?b|bytes?)\s*$", text, re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    factors = {
        "b": 1,
        "byte": 1,
        "bytes": 1,
        "kb": 1000,
        "kib": 1024,
        "mb": 1024**2,
        "mib": 1024**2,
        "gb": 1024**3,
        "gib": 1024**3,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    factor = factors.get(unit)
    return int(val * factor) if factor else None


def _parse_dmidecode_memory(stdout: str) -> tuple[int | None, tuple[MemorySlotData, ...]]:
    """Parse `dmidecode -t memory` sections for capacity and DIMM slots."""
    max_capacity: int | None = None
    slots: list[MemorySlotData] = []
    sections = stdout.split("\nHandle ")

    for section in sections:
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        if any("Physical Memory Array" in line for line in lines):
            for line in lines:
                if line.startswith("Maximum Capacity:"):
                    max_capacity = _parse_size_to_bytes(line.split(":", 1)[1])
        elif any("Memory Device" in line for line in lines):
            kv: dict[str, str] = {}
            for line in lines:
                if ":" in line:
                    k, v = line.split(":", 1)
                    kv[k.strip()] = v.strip()
            size_str = kv.get("Size", "")
            populated = bool(
                size_str and "no module installed" not in size_str.lower() and "unknown" not in size_str.lower()
            )
            size_bytes = _parse_size_to_bytes(size_str) if populated else None
            speed_match = re.search(r"(\d+)", kv.get("Configured Memory Speed") or kv.get("Speed") or "")
            speed_mts = int(speed_match.group(1)) if (populated and speed_match) else None
            mem_type = kv.get("Type")
            if mem_type and mem_type.lower() == "unknown":
                mem_type = None
            manufacturer = kv.get("Manufacturer")
            if manufacturer and manufacturer.lower() in {"unknown", "not specified", "no dimm"}:
                manufacturer = None
            slots.append(
                MemorySlotData(
                    locator=kv.get("Locator") or kv.get("Bank Locator"),
                    size_bytes=size_bytes,
                    memory_type=mem_type,
                    speed_mts=speed_mts,
                    manufacturer=manufacturer,
                    populated=populated,
                )
            )

    return max_capacity, tuple(slots)


def collect_memory(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> MemoryCollectorData:
    """Collect RAM statistics from /proc/meminfo, optional free, and optional dmidecode."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_memory

        return collect_windows_memory(cfg)
    if not environment.is_linux:
        return MemoryCollectorData(
            dmidecode_status="unavailable",
            notes=(
                CollectorNote(
                    source="/proc/meminfo",
                    status="unavailable",
                    message=f"Linux memory inspection is unavailable on {environment.system}.",
                ),
            ),
        )

    cmd_runner = runner or _default_runner(cfg)
    sources: list[str] = []
    notes: list[CollectorNote] = []
    mem: dict[str, int] = {}

    meminfo_res = _read_file(cfg.proc_root / "meminfo")
    if meminfo_res.status == "ok" and meminfo_res.content is not None:
        sources.append("/proc/meminfo")
        mem = _parse_meminfo(meminfo_res.content)
    else:
        notes.append(
            CollectorNote(
                source="/proc/meminfo",
                status="permission_required" if meminfo_res.status == "permission_required" else "unavailable",
                message=meminfo_res.error or "Could not read /proc/meminfo.",
            )
        )

    # Fallback to `free -b` only if /proc/meminfo failed to yield MemTotal.
    if "MemTotal" not in mem:
        free_res = cmd_runner("free", ("-b",))
        if free_res.status == "ok":
            for line in free_res.stdout.splitlines():
                if line.lower().startswith("mem:"):
                    cols = line.split()
                    if len(cols) >= 7:
                        mem["MemTotal"] = int(cols[1])
                        mem["MemFree"] = int(cols[3])
                        mem["MemAvailable"] = int(cols[6])
                        sources.append("free")

    total_slots: int | None = None
    occupied_slots: int | None = None
    max_capacity_bytes: int | None = None
    slots: tuple[MemorySlotData, ...] = ()
    dmidecode_status = "unknown"
    dmidecode_error: str | None = None

    if environment.is_wsl2:
        dmidecode_status = "virtualized"
        dmidecode_error = (
            "Physical memory slot and SMBIOS capacity details are unavailable inside WSL2."
        )
        notes.append(
            CollectorNote(
                source="dmidecode",
                status="virtualized",
                message=dmidecode_error,
            )
        )
    else:
        dmi_res = cmd_runner("dmidecode", ("-t", "memory"))
        if dmi_res.status == "ok":
            max_capacity_bytes, slots = _parse_dmidecode_memory(dmi_res.stdout)
            if slots:
                total_slots = len(slots)
                occupied_slots = sum(1 for slot in slots if slot.populated)
                dmidecode_status = "available"
                sources.append("dmidecode")
            else:
                dmidecode_status = "unavailable"
                dmidecode_error = "dmidecode returned no SMBIOS memory device records."
        else:
            dmidecode_status = (
                "permission_required"
                if dmi_res.status == "permission_required"
                else ("unsupported" if dmi_res.status == "unsupported" else "unavailable")
            )
            dmidecode_error = dmi_res.error or "dmidecode failed."
            notes.append(
                CollectorNote(
                    source="dmidecode",
                    status=dmidecode_status,
                    message=dmidecode_error,
                )
            )

    return MemoryCollectorData(
        total_bytes=mem.get("MemTotal"),
        available_bytes=mem.get("MemAvailable"),
        free_bytes=mem.get("MemFree"),
        buffers_bytes=mem.get("Buffers"),
        cached_bytes=mem.get("Cached"),
        swap_total_bytes=mem.get("SwapTotal"),
        swap_free_bytes=mem.get("SwapFree"),
        total_slots=total_slots,
        occupied_slots=occupied_slots,
        max_capacity_bytes=max_capacity_bytes,
        slots=slots,
        dmidecode_status=dmidecode_status,
        dmidecode_error=dmidecode_error,
        sources=tuple(sources),
        notes=tuple(notes),
    )


def _parse_uevent(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    data: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip()
    return data


def _parse_lspci_gpus(stdout: str) -> list[dict[str, str]]:
    """Extract VGA, 3D, or Display controller lines from `lspci -nn`."""
    gpus: list[dict[str, str]] = []
    pattern = re.compile(
        r"^(?P<slot>[0-9a-fA-F:.]+)\s+(?:VGA compatible controller|3D controller|Display controller)[^:]*:\s*(?P<desc>.+?)(?:\s+\[(?P<ven>[0-9a-fA-F]{4}):(?P<dev>[0-9a-fA-F]{4})\])?(?:\s+\(rev [^)]+\))?$"
    )
    for line in stdout.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        desc = match.group("desc").strip()
        ven = f"0x{match.group('ven').lower()}" if match.group("ven") else None
        dev = f"0x{match.group('dev').lower()}" if match.group("dev") else None
        gpus.append(
            {
                "slot": match.group("slot"),
                "name": desc,
                "vendor_id": ven or "",
                "device_id": dev or "",
                "vendor": _PCI_VENDORS.get(ven or "", ""),
            }
        )
    return gpus


def collect_gpu(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> GPUCollectorData:
    """Collect GPU/display information from /sys/class/drm, lspci, /dev/dxg, and nvidia-smi."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_gpu

        return collect_windows_gpu(cfg)
    if not environment.is_linux:
        return GPUCollectorData(
            notes=(
                CollectorNote(
                    source="/sys/class/drm",
                    status="unavailable",
                    message=f"Linux GPU inspection is unavailable on {environment.system}.",
                ),
            )
        )

    cmd_runner = runner or _default_runner(cfg)
    sources: list[str] = []
    notes: list[CollectorNote] = []
    devices: list[GPUDeviceData] = []
    by_slot: dict[str, GPUDeviceData] = {}

    drm_root = cfg.sys_root / "class" / "drm"
    if drm_root.exists():
        sources.append("/sys/class/drm")
        for card_dir in sorted(drm_root.iterdir(), key=lambda p: p.name):
            if not re.fullmatch(r"card\d+", card_dir.name):
                continue
            dev_dir = card_dir / "device"
            if not dev_dir.exists():
                continue
            vendor_raw = (_read_file(dev_dir / "vendor").content or "").strip().lower() or None
            device_raw = (_read_file(dev_dir / "device").content or "").strip().lower() or None
            uevent = _parse_uevent(_read_file(dev_dir / "uevent").content)
            driver = uevent.get("DRIVER")
            modalias = uevent.get("MODALIAS", "")
            slot = uevent.get("PCI_SLOT_NAME")
            if not vendor_raw and "PCI_ID" in uevent and ":" in uevent["PCI_ID"]:
                p_ven, p_dev = uevent["PCI_ID"].split(":", 1)
                vendor_raw = f"0x{p_ven.lower()}"
                device_raw = f"0x{p_dev.lower()}"

            if not driver and modalias.startswith("platform:"):
                driver = modalias.split(":", 1)[1] or None

            vendor_name = _PCI_VENDORS.get(vendor_raw or "")
            is_virtual = bool(
                vendor_raw in {"0x1414", "0x15ad", "0x1af4", "0x1234"}
                or driver in {"vgem", "virtio_gpu", "vmwgfx", "hyperv_drm"}
            )
            if vendor_name and device_raw:
                dev_name: str | None = f"{vendor_name} GPU ({device_raw})"
            elif driver == "vgem":
                vendor_name = vendor_name or "Linux Kernel"
                dev_name = "Virtual GEM DRM Device (vgem)"
            elif driver:
                dev_name = f"DRM Display Device ({card_dir.name}, {driver})"
            else:
                dev_name = None

            gpu = GPUDeviceData(
                name=dev_name,
                vendor=vendor_name,
                vendor_id=vendor_raw,
                device_id=device_raw,
                driver=driver,
                pci_slot=slot,
                drm_card=card_dir.name,
                is_virtual=is_virtual,
                source="/sys/class/drm",
            )
            devices.append(gpu)
            if slot:
                by_slot[slot.lower()] = gpu

    lspci_res = cmd_runner("lspci", ("-nn",))
    if lspci_res.status == "ok":
        lspci_gpus = _parse_lspci_gpus(lspci_res.stdout)
        if lspci_gpus:
            sources.append("lspci")
        for item in lspci_gpus:
            slot_key = item["slot"].lower()
            matched = by_slot.get(slot_key)
            if not matched and len(slot_key.split(":")) == 2:
                matched = by_slot.get(f"0000:{slot_key}")
            if matched:
                idx = devices.index(matched)
                devices[idx] = GPUDeviceData(
                    name=item["name"] or matched.name,
                    vendor=item["vendor"] or matched.vendor,
                    vendor_id=item["vendor_id"] or matched.vendor_id,
                    device_id=item["device_id"] or matched.device_id,
                    driver=matched.driver,
                    pci_slot=matched.pci_slot or item["slot"],
                    drm_card=matched.drm_card,
                    is_virtual=matched.is_virtual or (item["vendor_id"] in {"0x1414", "0x15ad", "0x1af4", "0x1234"}),
                    source="/sys/class/drm, lspci",
                )
            else:
                ven_id = item["vendor_id"] or None
                devices.append(
                    GPUDeviceData(
                        name=item["name"],
                        vendor=item["vendor"] or None,
                        vendor_id=ven_id,
                        device_id=item["device_id"] or None,
                        pci_slot=item["slot"],
                        is_virtual=ven_id in {"0x1414", "0x15ad", "0x1af4", "0x1234"},
                        source="lspci",
                    )
                )
    elif lspci_res.status != "unsupported":
        notes.append(
            CollectorNote(
                source="lspci",
                status=lspci_res.status,
                message=lspci_res.error or "lspci execution failed.",
            )
        )

    nvidia_res = cmd_runner(
        "nvidia-smi",
        ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"),
    )
    if nvidia_res.status == "ok" and nvidia_res.stdout.strip():
        sources.append("nvidia-smi")
        for line in nvidia_res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                vram_mib = _parse_int(parts[1])
                vram_bytes = vram_mib * 1024 * 1024 if vram_mib is not None else None
                # Enrich existing NVIDIA entry if present, else append.
                updated = False
                for idx, dev in enumerate(devices):
                    if (dev.vendor or "").lower() == "nvidia" or "nvidia" in (dev.name or "").lower():
                        devices[idx] = GPUDeviceData(
                            name=parts[0],
                            vendor="NVIDIA",
                            vendor_id=dev.vendor_id or "0x10de",
                            device_id=dev.device_id,
                            driver=dev.driver or "nvidia",
                            pci_slot=dev.pci_slot,
                            drm_card=dev.drm_card,
                            vram_bytes=vram_bytes,
                            driver_version=parts[2],
                            is_virtual=False,
                            source=f"{dev.source}, nvidia-smi" if dev.source else "nvidia-smi",
                        )
                        updated = True
                        break
                if not updated:
                    devices.append(
                        GPUDeviceData(
                            name=parts[0],
                            vendor="NVIDIA",
                            vendor_id="0x10de",
                            driver="nvidia",
                            vram_bytes=vram_bytes,
                            driver_version=parts[2],
                            is_virtual=False,
                            source="nvidia-smi",
                        )
                    )

    wsl_dxg_present = (cfg.dev_root / "dxg").exists()
    if wsl_dxg_present:
        sources.append("/dev/dxg")
        if not any(not d.is_virtual for d in devices):
            devices.append(
                GPUDeviceData(
                    name="WSL2 DirectX GPU Paravirtualization Device (/dev/dxg)",
                    vendor="Microsoft",
                    driver="dxgkrnl",
                    is_virtual=True,
                    source="/dev/dxg",
                )
            )
        notes.append(
            CollectorNote(
                source="/dev/dxg",
                status="virtualized",
                message="WSL2 exposes GPU compute via /dev/dxg paravirtualization; physical PCI GPU details may be hidden unless vendor tools such as nvidia-smi are available.",
            )
        )

    return GPUCollectorData(
        devices=tuple(devices),
        wsl_dxg_present=wsl_dxg_present,
        sources=tuple(dict.fromkeys(sources)),
        notes=tuple(notes),
    )


def _infer_storage_transport(name: str, dev_dir: Path) -> str | None:
    """Infer block device transport (nvme/sata/virtio/usb/mmc) from sysfs."""
    lower = name.lower()
    if lower.startswith("nvme"):
        return "nvme"
    if lower.startswith("vd"):
        return "virtio"
    if lower.startswith("mmcblk"):
        return "mmc"
    transport = (_read_file(dev_dir / "device" / "transport").content or "").strip().lower()
    if transport:
        return transport
    try:
        resolved = str((dev_dir / "device").resolve()).lower()
    except OSError:
        resolved = ""
    if "/nvme/" in resolved:
        return "nvme"
    if "/usb" in resolved:
        return "usb"
    if "/ata" in resolved:
        return "sata"
    return None


def collect_storage(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> StorageCollectorData:
    """Collect storage devices from /sys/block and optional lsblk."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_storage

        return collect_windows_storage(cfg)
    if not environment.is_linux:
        return StorageCollectorData(
            notes=(
                CollectorNote(
                    source="/sys/block",
                    status="unavailable",
                    message=f"Linux storage inspection is unavailable on {environment.system}.",
                ),
            )
        )

    cmd_runner = runner or _default_runner(cfg)
    sources: list[str] = []
    notes: list[CollectorNote] = []
    by_name: dict[str, StorageDeviceData] = {}

    block_root = cfg.sys_root / "block"
    if block_root.exists():
        sources.append("/sys/block")
        for dev_dir in sorted(block_root.iterdir(), key=lambda p: p.name):
            name = dev_dir.name
            if name.startswith(("loop", "ram")):
                continue
            sectors = _parse_int((_read_file(dev_dir / "size").content or "").strip())
            size_bytes = sectors * 512 if sectors is not None else None
            rotational_val = _parse_int((_read_file(dev_dir / "queue" / "rotational").content or "").strip())
            rotational = bool(rotational_val) if rotational_val in (0, 1) else None
            model = (_read_file(dev_dir / "device" / "model").content or "").strip() or None
            vendor = (_read_file(dev_dir / "device" / "vendor").content or "").strip() or None
            transport = _infer_storage_transport(name, dev_dir)
            is_virtual = bool(
                environment.is_wsl2
                or name.startswith("vd")
                or (model and "virtual disk" in model.lower())
            )
            by_name[name] = StorageDeviceData(
                name=name,
                device_type="disk",
                size_bytes=size_bytes,
                transport=transport,
                rotational=rotational,
                model=model,
                vendor=vendor,
                is_virtual=is_virtual,
                source="/sys/block",
            )

    lsblk_res = cmd_runner(
        "lsblk",
        ("-J", "-b", "-d", "-o", "NAME,SIZE,TYPE,TRAN,ROTA,MODEL,VENDOR"),
    )
    if lsblk_res.status == "ok":
        try:
            payload = json.loads(lsblk_res.stdout)
            blk_list = payload.get("blockdevices", [])
            if isinstance(blk_list, list):
                sources.append("lsblk")
            for item in blk_list:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "")
                if not name or name.startswith(("loop", "ram")):
                    continue
                if item.get("type") not in (None, "disk"):
                    continue
                existing = by_name.get(name)
                size_val = item.get("size")
                size_bytes = int(size_val) if isinstance(size_val, int) else (existing.size_bytes if existing else None)
                rota_raw = item.get("rota")
                rotational = (
                    bool(rota_raw)
                    if isinstance(rota_raw, (bool, int))
                    else (existing.rotational if existing else None)
                )
                tran = (str(item["tran"]).strip().lower() if item.get("tran") else None) or (
                    existing.transport if existing else None
                )
                model = (str(item["model"]).strip() if item.get("model") else None) or (
                    existing.model if existing else None
                )
                vendor = (str(item["vendor"]).strip() if item.get("vendor") else None) or (
                    existing.vendor if existing else None
                )
                is_virtual = bool(
                    (existing.is_virtual if existing else False)
                    or environment.is_wsl2
                    or (model and "virtual disk" in model.lower())
                )
                by_name[name] = StorageDeviceData(
                    name=name,
                    device_type=str(item.get("type") or "disk"),
                    size_bytes=size_bytes,
                    transport=tran,
                    rotational=rotational,
                    model=model,
                    vendor=vendor,
                    is_virtual=is_virtual,
                    source="/sys/block, lsblk" if existing else "lsblk",
                )
        except (json.JSONDecodeError, ValueError):
            notes.append(
                CollectorNote(
                    source="lsblk",
                    status="unavailable",
                    message="Could not parse lsblk JSON output.",
                )
            )
    elif lsblk_res.status != "unsupported":
        notes.append(
            CollectorNote(
                source="lsblk",
                status=lsblk_res.status,
                message=lsblk_res.error or "lsblk execution failed.",
            )
        )

    return StorageCollectorData(
        devices=tuple(by_name.values()),
        sources=tuple(dict.fromkeys(sources)),
        notes=tuple(notes),
    )


def _read_dmi_field(dmi_dir: Path, filename: str, *, is_wsl2: bool) -> DMIFieldReading:
    source = f"/sys/class/dmi/id/{filename}"
    if not dmi_dir.exists():
        return DMIFieldReading(
            value=None,
            source=source,
            status="virtualized" if is_wsl2 else "unavailable",
            error=(
                "DMI/SMBIOS sysfs interface (/sys/class/dmi/id) is not exposed in WSL2."
                if is_wsl2
                else "/sys/class/dmi/id does not exist on this system."
            ),
        )
    res = _read_file(dmi_dir / filename)
    if res.status == "ok":
        cleaned = (res.content or "").strip()
        if cleaned:
            return DMIFieldReading(value=cleaned, source=source, status="available")
        return DMIFieldReading(
            value=None,
            source=source,
            status="unavailable",
            error=f"{source} is empty.",
        )
    if res.status == "permission_required":
        return DMIFieldReading(
            value=None,
            source=source,
            status="permission_required",
            error=res.error or f"Permission required to read {source}.",
        )
    return DMIFieldReading(
        value=None,
        source=source,
        status="unavailable",
        error=res.error or f"{source} is unavailable.",
    )


def collect_dmi(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
) -> DMICollectorData:
    """Collect motherboard and BIOS information from /sys/class/dmi/id."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_dmi

        return collect_windows_dmi()
    dmi_dir = cfg.sys_root / "class" / "dmi" / "id"

    if not environment.is_linux:
        unavail = lambda field: DMIFieldReading(
            value=None,
            source=f"/sys/class/dmi/id/{field}",
            status="unavailable",
            error=f"Linux DMI sysfs is unavailable on {environment.system}.",
        )
        return DMICollectorData(
            board_vendor=unavail("board_vendor"),
            board_name=unavail("board_name"),
            board_version=unavail("board_version"),
            sys_vendor=unavail("sys_vendor"),
            product_name=unavail("product_name"),
            bios_vendor=unavail("bios_vendor"),
            bios_version=unavail("bios_version"),
            bios_date=unavail("bios_date"),
        )

    readings = {
        name: _read_dmi_field(dmi_dir, name, is_wsl2=environment.is_wsl2)
        for name in (
            "board_vendor",
            "board_name",
            "board_version",
            "sys_vendor",
            "product_name",
            "bios_vendor",
            "bios_version",
            "bios_date",
        )
    }
    sources = ("/sys/class/dmi/id",) if dmi_dir.exists() else ()
    notes: list[CollectorNote] = []
    if not dmi_dir.exists():
        notes.append(
            CollectorNote(
                source="/sys/class/dmi/id",
                status="virtualized" if environment.is_wsl2 else "unavailable",
                message=(
                    "Motherboard and BIOS SMBIOS data are not exposed under WSL2."
                    if environment.is_wsl2
                    else "/sys/class/dmi/id is not available."
                ),
            )
        )

    return DMICollectorData(
        board_vendor=readings["board_vendor"],
        board_name=readings["board_name"],
        board_version=readings["board_version"],
        sys_vendor=readings["sys_vendor"],
        product_name=readings["product_name"],
        bios_vendor=readings["bios_vendor"],
        bios_version=readings["bios_version"],
        bios_date=readings["bios_date"],
        sources=sources,
        notes=tuple(notes),
    )


def collect_os(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
) -> OSCollectorData:
    """Collect operating system and kernel details from /etc/os-release and uname."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    if environment.is_windows:
        from hardwaregpt.windows_collectors import collect_windows_os

        return collect_windows_os()
    sources: list[str] = []
    notes: list[CollectorNote] = []

    os_id: str | None = None
    os_version: str | None = None
    os_name: str | None = environment.os_name

    if environment.is_linux:
        res = _read_file(cfg.etc_root / "os-release")
        if res.status == "ok" and res.content is not None:
            sources.append("/etc/os-release")
            kv: dict[str, str] = {}
            for line in res.content.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                kv[k.strip()] = v.strip().strip('"').strip("'")
            os_name = kv.get("PRETTY_NAME") or kv.get("NAME") or os_name
            os_id = kv.get("ID")
            os_version = kv.get("VERSION_ID") or kv.get("VERSION")
        else:
            notes.append(
                CollectorNote(
                    source="/etc/os-release",
                    status="unavailable",
                    message=res.error or "Could not read /etc/os-release.",
                )
            )

    uname = platform.uname()
    sources.append("uname")

    return OSCollectorData(
        os_name=os_name,
        os_id=os_id,
        os_version=os_version,
        kernel_name=environment.system or uname.system,
        kernel_release=environment.release or uname.release,
        kernel_version=uname.version or None,
        architecture=environment.machine or uname.machine,
        hostname=uname.node or None,
        is_wsl2=environment.is_wsl2,
        sources=tuple(sources),
        notes=tuple(notes),
    )
