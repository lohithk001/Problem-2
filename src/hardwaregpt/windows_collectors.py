"""Read-only hardware collectors for native Windows hosts."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
from typing import Any, Callable

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows platforms
    winreg = None  # type: ignore[assignment]

from hardwaregpt.collectors import (
    CollectorNote,
    CPUCollectorData,
    DMICollectorData,
    DMIFieldReading,
    GPUCollectorData,
    GPUDeviceData,
    MemoryCollectorData,
    MemorySlotData,
    OSCollectorData,
    StorageCollectorData,
    StorageDeviceData,
)
from hardwaregpt.config import AppConfig

_DISPLAY_CLASS_GUID = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_DISK_ENUM_KEY = r"SYSTEM\CurrentControlSet\Services\disk\Enum"
_BIOS_KEY = r"HARDWARE\DESCRIPTION\System\BIOS"
_CPU_KEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor"

# Fixed read-only CIM queries; user input is never interpolated into these commands.
_STATIC_CIM_QUERIES: dict[str, str] = {
    "cpu": (
        "Get-CimInstance Win32_Processor | "
        "Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | "
        "ConvertTo-Json -Compress"
    ),
    "memory": (
        "$arr = Get-CimInstance Win32_PhysicalMemoryArray | Select-Object MemoryDevices,MaxCapacity; "
        "$dimms = Get-CimInstance Win32_PhysicalMemory | Select-Object DeviceLocator,Capacity,Speed,Manufacturer,SMBIOSMemoryType; "
        "@{ array = @($arr); dimms = @($dimms) } | ConvertTo-Json -Depth 4 -Compress"
    ),
    "gpu": (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterCompatibility,AdapterRAM,DriverVersion | "
        "ConvertTo-Json -Compress"
    ),
    "storage": (
        "Get-PhysicalDisk | "
        "Select-Object DeviceId,FriendlyName,MediaType,BusType,Size | "
        "ConvertTo-Json -Compress"
    ),
}


def _read_reg_value(key_path: str, value_name: str) -> Any | None:
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            val, _ = winreg.QueryValueEx(key, value_name)
            return val
    except OSError:
        return None


def _enum_reg_subkeys(key_path: str) -> list[str]:
    if winreg is None:
        return []
    subkeys: list[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            idx = 0
            while True:
                try:
                    subkeys.append(winreg.EnumKey(key, idx))
                    idx += 1
                except OSError:
                    break
    except OSError:
        return []
    return subkeys


def run_static_cim_query(
    query_key: str,
    *,
    config: AppConfig | None = None,
) -> Any | None:
    """Execute a fixed read-only PowerShell CIM query and parse JSON output."""
    script = _STATIC_CIM_QUERIES.get(query_key)
    if not script:
        return None
    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps_exe:
        return None
    cfg = config or AppConfig()
    try:
        completed = subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-Command", script],
            shell=False,
            capture_output=True,
            text=False,
            timeout=cfg.command_timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if completed.returncode != 0 or not completed.stdout:
        return None
    raw = completed.stdout[: cfg.max_output_bytes].decode("utf-8", errors="replace").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


CimQueryFunc = Callable[[str], Any | None]


def _as_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def collect_windows_cpu(
    config: AppConfig | None = None,
    *,
    cim_query: CimQueryFunc | None = None,
) -> CPUCollectorData:
    """Collect Windows CPU facts from registry and optional Win32_Processor CIM."""
    cfg = config or AppConfig()
    q = cim_query or (lambda key: run_static_cim_query(key, config=cfg))

    subkeys = [s for s in _enum_reg_subkeys(_CPU_KEY) if s.isdigit()]
    logical_reg = len(subkeys) if subkeys else os.cpu_count()
    first_cpu = f"{_CPU_KEY}\\{subkeys[0]}" if subkeys else f"{_CPU_KEY}\\0"

    model_reg = _read_reg_value(first_cpu, "ProcessorNameString")
    vendor_reg = _read_reg_value(first_cpu, "VendorIdentifier")
    mhz_reg = _read_reg_value(first_cpu, "~MHz")
    sources: list[str] = []
    if model_reg or logical_reg:
        sources.append("winreg:CentralProcessor")

    cim_rows = _as_list(q("cpu"))
    cim_first = cim_rows[0] if cim_rows else {}
    if cim_first:
        sources.append("CIM:Win32_Processor")

    physical_cores = cim_first.get("NumberOfCores")
    logical_processors = cim_first.get("NumberOfLogicalProcessors") or logical_reg
    max_mhz = cim_first.get("MaxClockSpeed")
    sockets = len(cim_rows) if cim_rows else None

    return CPUCollectorData(
        model_name=(cim_first.get("Name") or model_reg or None),
        vendor_id=(cim_first.get("Manufacturer") or vendor_reg or None),
        architecture=platform.machine() or None,
        logical_processors=int(logical_processors) if logical_processors is not None else None,
        physical_cores=int(physical_cores) if physical_cores is not None else None,
        sockets=sockets,
        current_mhz=float(mhz_reg) if isinstance(mhz_reg, (int, float)) else None,
        max_mhz=float(max_mhz) if isinstance(max_mhz, (int, float)) else None,
        hypervisor_detected=False,
        sources=tuple(sources),
    )


def _get_windows_memory_status() -> tuple[int | None, int | None]:
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None, None

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def collect_windows_memory(
    config: AppConfig | None = None,
    *,
    cim_query: CimQueryFunc | None = None,
) -> MemoryCollectorData:
    """Collect Windows RAM facts from GlobalMemoryStatusEx and optional CIM."""
    cfg = config or AppConfig()
    q = cim_query or (lambda key: run_static_cim_query(key, config=cfg))
    total_bytes, avail_bytes = _get_windows_memory_status()
    sources: list[str] = ["GlobalMemoryStatusEx"] if total_bytes is not None else []
    notes: list[CollectorNote] = []

    cim_mem = q("memory")
    total_slots: int | None = None
    occupied_slots: int | None = None
    max_capacity_bytes: int | None = None
    slots: list[MemorySlotData] = []
    dmi_status = "unavailable"
    dmi_error: str | None = (
        "Physical RAM slot details require Windows CIM (Win32_PhysicalMemory), which was not accessible in this session."
    )

    if isinstance(cim_mem, dict):
        arrays = _as_list(cim_mem.get("array"))
        dimms = _as_list(cim_mem.get("dimms"))
        if arrays or dimms:
            sources.append("CIM:Win32_PhysicalMemory")
            dmi_status = "available"
            dmi_error = None
            if arrays:
                mem_devices = sum(
                    int(a["MemoryDevices"])
                    for a in arrays
                    if isinstance(a.get("MemoryDevices"), int)
                )
                total_slots = mem_devices or None
                max_kb = sum(
                    int(a["MaxCapacity"])
                    for a in arrays
                    if isinstance(a.get("MaxCapacity"), int)
                )
                max_capacity_bytes = max_kb * 1024 if max_kb > 0 else None
            for dimm in dimms:
                cap = dimm.get("Capacity")
                cap_int = int(cap) if isinstance(cap, (int, str)) and str(cap).isdigit() else None
                speed = dimm.get("Speed")
                slots.append(
                    MemorySlotData(
                        locator=dimm.get("DeviceLocator"),
                        size_bytes=cap_int,
                        speed_mts=int(speed) if isinstance(speed, int) else None,
                        manufacturer=str(dimm["Manufacturer"]).strip()
                        if dimm.get("Manufacturer")
                        else None,
                        populated=bool(cap_int and cap_int > 0),
                    )
                )
            occupied_slots = sum(1 for s in slots if s.populated)
            if total_slots is None and occupied_slots:
                total_slots = occupied_slots
    else:
        notes.append(
            CollectorNote(
                source="CIM:Win32_PhysicalMemory",
                status="unavailable",
                message=dmi_error,
            )
        )

    return MemoryCollectorData(
        total_bytes=total_bytes,
        available_bytes=avail_bytes,
        free_bytes=avail_bytes,
        total_slots=total_slots,
        occupied_slots=occupied_slots,
        max_capacity_bytes=max_capacity_bytes,
        slots=tuple(slots),
        dmidecode_status=dmi_status,
        dmidecode_error=dmi_error,
        sources=tuple(sources),
        notes=tuple(notes),
    )


def _infer_vendor(name: str | None) -> str | None:
    if not name:
        return None
    lower = name.lower()
    if "nvidia" in lower:
        return "NVIDIA"
    if "amd" in lower or "radeon" in lower:
        return "AMD"
    if "intel" in lower:
        return "Intel"
    return None


def collect_windows_gpu(
    config: AppConfig | None = None,
    *,
    cim_query: CimQueryFunc | None = None,
) -> GPUCollectorData:
    """Collect Windows GPU facts from display class registry and optional CIM."""
    cfg = config or AppConfig()
    q = cim_query or (lambda key: run_static_cim_query(key, config=cfg))
    devices: list[GPUDeviceData] = []
    sources: list[str] = []

    cim_gpus = _as_list(q("gpu"))
    if cim_gpus:
        sources.append("CIM:Win32_VideoController")
        for row in cim_gpus:
            name = row.get("Name")
            ram = row.get("AdapterRAM")
            devices.append(
                GPUDeviceData(
                    name=name,
                    vendor=row.get("AdapterCompatibility") or _infer_vendor(name),
                    driver_version=row.get("DriverVersion"),
                    vram_bytes=int(ram) if isinstance(ram, int) and ram > 0 else None,
                    is_virtual=False,
                    source="CIM:Win32_VideoController",
                )
            )
    else:
        for sub in _enum_reg_subkeys(_DISPLAY_CLASS_GUID):
            if not sub.isdigit():
                continue
            key_path = f"{_DISPLAY_CLASS_GUID}\\{sub}"
            desc = _read_reg_value(key_path, "DriverDesc")
            if not desc:
                continue
            ver = _read_reg_value(key_path, "DriverVersion")
            provider = _read_reg_value(key_path, "ProviderName")
            qw_mem = _read_reg_value(key_path, "HardwareInformation.qwMemorySize")
            vram_bytes = int(qw_mem) if isinstance(qw_mem, int) and qw_mem > 0 else None
            devices.append(
                GPUDeviceData(
                    name=str(desc),
                    vendor=_infer_vendor(str(desc)) or (str(provider) if provider else None),
                    driver_version=str(ver) if ver else None,
                    vram_bytes=vram_bytes,
                    is_virtual=False,
                    source="winreg:DisplayClass",
                )
            )
        if devices:
            sources.append("winreg:DisplayClass")

    return GPUCollectorData(
        devices=tuple(devices),
        wsl_dxg_present=False,
        sources=tuple(sources),
    )


def _parse_pnp_disk(pnp_id: str, index: int) -> StorageDeviceData:
    lower = pnp_id.lower()
    transport: str | None = None
    if "ven_nvme" in lower or pnp_id.upper().startswith("NVME\\"):
        transport = "nvme"
    elif "ven_ata" in lower or "sata" in lower or pnp_id.upper().startswith("IDE\\"):
        transport = "sata"
    elif "usbstor" in lower or pnp_id.upper().startswith("USB"):
        transport = "usb"

    prod_match = re.search(r"Prod_([^\\&]+)", pnp_id, re.IGNORECASE)
    model = prod_match.group(1).replace("_", " ").strip() if prod_match else pnp_id
    rotational: bool | None = False if transport == "nvme" else None

    return StorageDeviceData(
        name=f"PhysicalDrive{index}",
        device_type="disk",
        size_bytes=None,
        transport=transport,
        rotational=rotational,
        model=model,
        is_virtual=False,
        source="winreg:DiskEnum",
    )


def collect_windows_storage(
    config: AppConfig | None = None,
    *,
    cim_query: CimQueryFunc | None = None,
) -> StorageCollectorData:
    """Collect Windows physical disks from CIM Get-PhysicalDisk or disk\\Enum registry."""
    cfg = config or AppConfig()
    q = cim_query or (lambda key: run_static_cim_query(key, config=cfg))
    devices: list[StorageDeviceData] = []
    sources: list[str] = []

    cim_disks = _as_list(q("storage"))
    if cim_disks:
        sources.append("CIM:Get-PhysicalDisk")
        for idx, row in enumerate(cim_disks):
            bus = str(row.get("BusType") or "").strip().lower() or None
            media = str(row.get("MediaType") or "").strip().lower()
            rotational: bool | None = (
                False if media == "ssd" else (True if media == "hdd" else None)
            )
            size_val = row.get("Size")
            dev_id = row.get("DeviceId")
            devices.append(
                StorageDeviceData(
                    name=f"PhysicalDrive{dev_id if dev_id is not None else idx}",
                    device_type="disk",
                    size_bytes=int(size_val) if isinstance(size_val, int) else None,
                    transport=bus,
                    rotational=rotational,
                    model=row.get("FriendlyName"),
                    is_virtual=False,
                    source="CIM:Get-PhysicalDisk",
                )
            )
    else:
        count = _read_reg_value(_DISK_ENUM_KEY, "Count")
        if isinstance(count, int) and count > 0:
            sources.append("winreg:DiskEnum")
            for idx in range(count):
                pnp_id = _read_reg_value(_DISK_ENUM_KEY, str(idx))
                if isinstance(pnp_id, str) and pnp_id.strip():
                    devices.append(_parse_pnp_disk(pnp_id.strip(), idx))

    return StorageCollectorData(
        devices=tuple(devices),
        sources=tuple(sources),
    )


def collect_windows_dmi() -> DMICollectorData:
    """Collect motherboard and BIOS information from Windows BIOS registry key."""

    def read_dmi(reg_name: str) -> DMIFieldReading:
        val = _read_reg_value(_BIOS_KEY, reg_name)
        source = f"winreg:BIOS\\{reg_name}"
        if isinstance(val, str) and val.strip():
            return DMIFieldReading(value=val.strip(), source=source, status="available")
        return DMIFieldReading(
            value=None,
            source=source,
            status="unavailable",
            error=f"{source} was not present in the Windows registry.",
        )

    return DMICollectorData(
        board_vendor=read_dmi("BaseBoardManufacturer"),
        board_name=read_dmi("BaseBoardProduct"),
        board_version=read_dmi("BaseBoardVersion"),
        sys_vendor=read_dmi("SystemManufacturer"),
        product_name=read_dmi("SystemProductName"),
        bios_vendor=read_dmi("BIOSVendor"),
        bios_version=read_dmi("BIOSVersion"),
        bios_date=read_dmi("BIOSReleaseDate"),
        sources=("winreg:BIOS",) if winreg is not None else (),
    )


def collect_windows_os() -> OSCollectorData:
    """Collect Windows operating system and kernel/build details."""
    uname = platform.uname()
    return OSCollectorData(
        os_name=f"{uname.system} {uname.release}".strip(),
        os_id="windows",
        os_version=uname.version or uname.release,
        kernel_name=uname.system,
        kernel_release=uname.release,
        kernel_version=uname.version or None,
        architecture=uname.machine or None,
        hostname=uname.node or None,
        is_wsl2=False,
        sources=("platform.uname",),
    )
