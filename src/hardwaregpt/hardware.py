"""Hardware normalisation and high-level inspection orchestrators."""

from __future__ import annotations

from hardwaregpt.collectors import (
    CPUCollectorData,
    CommandRunner,
    DMICollectorData,
    DMIFieldReading,
    GPUCollectorData,
    MemoryCollectorData,
    OSCollectorData,
    StorageCollectorData,
    StorageDeviceData,
    collect_cpu,
    collect_dmi,
    collect_gpu,
    collect_memory,
    collect_os,
    collect_storage,
)
from hardwaregpt.config import AppConfig, EnvironmentInfo, detect_environment
from hardwaregpt.schemas import (
    AvailabilityStatus,
    BIOSInfo,
    CPUInfo,
    GPUDeviceInfo,
    GPUInfo,
    HardwareField,
    HardwareNote,
    MemoryInfo,
    MemorySlotInfo,
    MotherboardInfo,
    OSInfo,
    StorageDeviceInfo,
    StorageInfo,
    SystemSummary,
)

_BYTES_PER_GIB = 1024**3
_BYTES_PER_GB = 1000**3


def _joined_sources(sources: tuple[str, ...], fallback: str) -> str:
    return ", ".join(sources) if sources else fallback


def _map_status(raw_status: str) -> AvailabilityStatus:
    try:
        return AvailabilityStatus(raw_status)
    except ValueError:
        return AvailabilityStatus.UNKNOWN


def _normalize_notes(raw_notes: tuple[object, ...]) -> tuple[HardwareNote, ...]:
    result: list[HardwareNote] = []
    for note in raw_notes:
        source = getattr(note, "source", "system")
        status = _map_status(str(getattr(note, "status", "unknown")))
        message = str(getattr(note, "message", ""))
        result.append(HardwareNote(source=source, status=status, message=message))
    return tuple(result)


def _field_from_value(
    value: object | None,
    *,
    source: str,
    unit: str | None = None,
    missing_status: AvailabilityStatus = AvailabilityStatus.UNAVAILABLE,
    missing_error: str | None = None,
    virtualized: bool = False,
) -> HardwareField:
    if value is not None:
        return HardwareField(
            value=value,
            source=source,
            status=AvailabilityStatus.VIRTUALIZED if virtualized else AvailabilityStatus.AVAILABLE,
            unit=unit,
        )
    return HardwareField(
        value=None,
        source=source,
        status=missing_status,
        unit=unit,
        error=missing_error,
    )


def _bytes_to_gib(byte_count: int | None) -> float | None:
    if byte_count is None:
        return None
    return round(byte_count / _BYTES_PER_GIB, 2)


def _bytes_to_gb(byte_count: int | None) -> float | None:
    if byte_count is None:
        return None
    return round(byte_count / _BYTES_PER_GB, 2)


def normalize_cpu(data: CPUCollectorData, *, is_linux: bool = True) -> CPUInfo:
    """Normalize collected CPU facts into a validated CPUInfo schema."""
    source = _joined_sources(data.sources, "/proc/cpuinfo")
    missing_status = (
        AvailabilityStatus.UNAVAILABLE if is_linux else AvailabilityStatus.UNSUPPORTED
    )
    missing_msg = (
        data.notes[0].message if data.notes else "CPU field was not reported by available sources."
    )

    return CPUInfo(
        model_name=_field_from_value(
            data.model_name, source=source, missing_status=missing_status, missing_error=missing_msg
        ),
        vendor_id=_field_from_value(
            data.vendor_id, source=source, missing_status=missing_status, missing_error=missing_msg
        ),
        architecture=_field_from_value(
            data.architecture, source=source, missing_status=missing_status, missing_error=missing_msg
        ),
        physical_cores=_field_from_value(
            data.physical_cores,
            source=source,
            unit="cores",
            missing_status=missing_status,
            missing_error="Physical core count could not be determined from /proc/cpuinfo or lscpu.",
        ),
        logical_processors=_field_from_value(
            data.logical_processors,
            source=source,
            unit="threads",
            missing_status=missing_status,
            missing_error=missing_msg,
        ),
        sockets=_field_from_value(
            data.sockets,
            source=source,
            unit="sockets",
            missing_status=missing_status,
            missing_error="Socket count was not reported.",
        ),
        threads_per_core=_field_from_value(
            data.threads_per_core,
            source="lscpu" if "lscpu" in data.sources else source,
            unit="threads",
            missing_status=missing_status,
            missing_error="Threads per core requires lscpu topology output.",
        ),
        current_mhz=_field_from_value(
            data.current_mhz,
            source="/proc/cpuinfo" if "/proc/cpuinfo" in data.sources else source,
            unit="MHz",
            missing_status=missing_status,
            missing_error="CPU MHz was not reported.",
        ),
        max_mhz=_field_from_value(
            data.max_mhz,
            source="lscpu" if "lscpu" in data.sources else source,
            unit="MHz",
            missing_status=missing_status,
            missing_error="CPU max MHz was not reported by lscpu.",
        ),
        virtualized=HardwareField(
            value=data.hypervisor_detected,
            source=source,
            status=AvailabilityStatus.AVAILABLE,
        ),
        hypervisor_vendor=_field_from_value(
            data.hypervisor_vendor,
            source="lscpu" if "lscpu" in data.sources else source,
            missing_status=AvailabilityStatus.UNAVAILABLE,
            missing_error="No hypervisor vendor string reported.",
        ),
        notes=_normalize_notes(data.notes),
    )


def _derive_ram_upgradeable(
    data: MemoryCollectorData,
    dmi_status: AvailabilityStatus,
) -> HardwareField:
    if dmi_status != AvailabilityStatus.AVAILABLE:
        return HardwareField(
            value=None,
            source="dmidecode",
            status=dmi_status,
            error=data.dmidecode_error
            or "RAM upgradeability cannot be verified without physical SMBIOS memory slot data.",
        )

    if data.total_slots is None or data.occupied_slots is None:
        return HardwareField(
            value=None,
            source="dmidecode",
            status=AvailabilityStatus.UNKNOWN,
            error="SMBIOS memory slots could not be counted.",
        )

    if data.occupied_slots < data.total_slots:
        return HardwareField(
            value=True,
            source="dmidecode",
            status=AvailabilityStatus.AVAILABLE,
        )

    if data.max_capacity_bytes is not None and data.total_bytes is not None:
        can_replace_higher = data.total_bytes < data.max_capacity_bytes
        return HardwareField(
            value=can_replace_higher,
            source="/proc/meminfo, dmidecode",
            status=AvailabilityStatus.AVAILABLE,
        )

    return HardwareField(
        value=None,
        source="dmidecode",
        status=AvailabilityStatus.UNKNOWN,
        error="All memory slots appear occupied and maximum motherboard capacity is unknown.",
    )


def normalize_memory(data: MemoryCollectorData, *, is_linux: bool = True) -> MemoryInfo:
    """Normalize collected memory facts into a validated MemoryInfo schema."""
    mem_source = _joined_sources(
        tuple(s for s in data.sources if s != "dmidecode"),
        "/proc/meminfo",
    )
    missing_status = (
        AvailabilityStatus.UNAVAILABLE if is_linux else AvailabilityStatus.UNSUPPORTED
    )
    dmi_status = _map_status(data.dmidecode_status)

    slots = tuple(
        MemorySlotInfo(
            locator=slot.locator,
            populated=slot.populated,
            size_bytes=slot.size_bytes,
            size_gib=_bytes_to_gib(slot.size_bytes),
            memory_type=slot.memory_type,
            speed_mts=slot.speed_mts,
            manufacturer=slot.manufacturer,
        )
        for slot in data.slots
    )

    return MemoryInfo(
        memory_total_bytes=_field_from_value(
            data.total_bytes,
            source=mem_source,
            unit="bytes",
            missing_status=missing_status,
            missing_error="Total memory was not reported.",
        ),
        memory_total_gib=_field_from_value(
            _bytes_to_gib(data.total_bytes),
            source=mem_source,
            unit="GiB",
            missing_status=missing_status,
            missing_error="Total memory was not reported.",
        ),
        memory_available_bytes=_field_from_value(
            data.available_bytes,
            source=mem_source,
            unit="bytes",
            missing_status=missing_status,
            missing_error="Available memory was not reported.",
        ),
        memory_available_gib=_field_from_value(
            _bytes_to_gib(data.available_bytes),
            source=mem_source,
            unit="GiB",
            missing_status=missing_status,
            missing_error="Available memory was not reported.",
        ),
        memory_free_bytes=_field_from_value(
            data.free_bytes,
            source=mem_source,
            unit="bytes",
            missing_status=missing_status,
            missing_error="Free memory was not reported.",
        ),
        swap_total_bytes=_field_from_value(
            data.swap_total_bytes,
            source=mem_source,
            unit="bytes",
            missing_status=missing_status,
            missing_error="Swap total was not reported.",
        ),
        swap_free_bytes=_field_from_value(
            data.swap_free_bytes,
            source=mem_source,
            unit="bytes",
            missing_status=missing_status,
            missing_error="Swap free was not reported.",
        ),
        memory_slots=_field_from_value(
            data.total_slots,
            source="dmidecode",
            unit="slots",
            missing_status=dmi_status,
            missing_error=data.dmidecode_error,
        ),
        memory_slots_occupied=_field_from_value(
            data.occupied_slots,
            source="dmidecode",
            unit="slots",
            missing_status=dmi_status,
            missing_error=data.dmidecode_error,
        ),
        memory_max_capacity_bytes=_field_from_value(
            data.max_capacity_bytes,
            source="dmidecode",
            unit="bytes",
            missing_status=dmi_status if data.total_slots is None else AvailabilityStatus.UNAVAILABLE,
            missing_error=data.dmidecode_error or "Maximum memory capacity was not reported in SMBIOS.",
        ),
        memory_max_capacity_gib=_field_from_value(
            _bytes_to_gib(data.max_capacity_bytes),
            source="dmidecode",
            unit="GiB",
            missing_status=dmi_status if data.total_slots is None else AvailabilityStatus.UNAVAILABLE,
            missing_error=data.dmidecode_error or "Maximum memory capacity was not reported in SMBIOS.",
        ),
        ram_upgradeable=_derive_ram_upgradeable(data, dmi_status),
        slots=slots,
        notes=_normalize_notes(data.notes),
    )


def normalize_gpu(
    data: GPUCollectorData,
    *,
    is_linux: bool = True,
    is_windows: bool = False,
) -> GPUInfo:
    """Normalize collected GPU facts into a validated GPUInfo schema."""
    source = _joined_sources(data.sources, "/sys/class/drm")
    missing_status = (
        AvailabilityStatus.UNAVAILABLE if is_linux else AvailabilityStatus.UNSUPPORTED
    )
    normalized_devices: list[GPUDeviceInfo] = []
    for dev in data.devices:
        dev_source = dev.source or source
        normalized_devices.append(
            GPUDeviceInfo(
                name=_field_from_value(
                    dev.name,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="GPU model name could not be resolved.",
                    virtualized=dev.is_virtual,
                ),
                vendor=_field_from_value(
                    dev.vendor,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="GPU vendor could not be resolved.",
                    virtualized=dev.is_virtual,
                ),
                driver=_field_from_value(
                    dev.driver,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Kernel/user GPU driver was not reported.",
                    virtualized=dev.is_virtual,
                ),
                pci_slot=_field_from_value(
                    dev.pci_slot,
                    source=dev_source,
                    missing_status=AvailabilityStatus.VIRTUALIZED if dev.is_virtual else AvailabilityStatus.UNAVAILABLE,
                    missing_error="PCI slot is not exposed for this device.",
                ),
                vram_bytes=_field_from_value(
                    dev.vram_bytes,
                    source=dev_source,
                    unit="bytes",
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Dedicated VRAM size was not reported.",
                ),
                vram_gib=_field_from_value(
                    _bytes_to_gib(dev.vram_bytes),
                    source=dev_source,
                    unit="GiB",
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Dedicated VRAM size was not reported.",
                ),
                driver_version=_field_from_value(
                    dev.driver_version,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="GPU driver version was not reported.",
                ),
                is_virtual=dev.is_virtual,
            )
        )

    gpu_count = HardwareField(
        value=len(normalized_devices) if is_linux else None,
        source=source,
        status=AvailabilityStatus.AVAILABLE if is_linux else missing_status,
        unit="devices" if is_linux else None,
        error=None if is_linux else "Linux GPU inspection is unsupported on this OS.",
    )
    dxg_applicable = is_linux and not is_windows
    wsl_dxg = HardwareField(
        value=data.wsl_dxg_present if dxg_applicable else None,
        source="/dev/dxg",
        status=AvailabilityStatus.AVAILABLE if dxg_applicable else AvailabilityStatus.UNSUPPORTED,
        error=None if dxg_applicable else "WSL2 /dev/dxg is only applicable on Linux.",
    )

    return GPUInfo(
        gpu_count=gpu_count,
        wsl_dxg_present=wsl_dxg,
        devices=tuple(normalized_devices),
        notes=_normalize_notes(data.notes),
    )


def _classify_media_type(dev: StorageDeviceData) -> str | None:
    if dev.is_virtual:
        if dev.transport == "nvme":
            return "Virtual NVMe Disk"
        return "Virtual Disk"
    if dev.transport == "nvme":
        return "NVMe SSD"
    if dev.transport in {"sata", "ata"}:
        if dev.rotational is False:
            return "SATA SSD"
        if dev.rotational is True:
            return "SATA HDD"
        return "SATA Disk"
    if dev.rotational is False:
        return "SSD"
    if dev.rotational is True:
        return "HDD"
    return None


def normalize_storage(data: StorageCollectorData, *, is_linux: bool = True) -> StorageInfo:
    """Normalize collected storage devices into a validated StorageInfo schema."""
    source = _joined_sources(data.sources, "/sys/block")
    missing_status = (
        AvailabilityStatus.UNAVAILABLE if is_linux else AvailabilityStatus.UNSUPPORTED
    )
    normalized: list[StorageDeviceInfo] = []

    for dev in data.devices:
        dev_source = dev.source or source
        media_type = _classify_media_type(dev)
        normalized.append(
            StorageDeviceInfo(
                name=HardwareField(
                    value=dev.name,
                    source=dev_source,
                    status=AvailabilityStatus.VIRTUALIZED if dev.is_virtual else AvailabilityStatus.AVAILABLE,
                ),
                size_bytes=_field_from_value(
                    dev.size_bytes,
                    source=dev_source,
                    unit="bytes",
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Block device capacity was not reported.",
                    virtualized=dev.is_virtual,
                ),
                size_gb=_field_from_value(
                    _bytes_to_gb(dev.size_bytes),
                    source=dev_source,
                    unit="GB",
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Block device capacity was not reported.",
                    virtualized=dev.is_virtual,
                ),
                size_gib=_field_from_value(
                    _bytes_to_gib(dev.size_bytes),
                    source=dev_source,
                    unit="GiB",
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Block device capacity was not reported.",
                    virtualized=dev.is_virtual,
                ),
                transport=_field_from_value(
                    dev.transport,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNKNOWN,
                    missing_error="Storage bus/transport could not be determined.",
                    virtualized=dev.is_virtual,
                ),
                media_type=_field_from_value(
                    media_type,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNKNOWN,
                    missing_error="Media type could not be classified.",
                    virtualized=dev.is_virtual,
                ),
                rotational=_field_from_value(
                    dev.rotational,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNKNOWN,
                    missing_error="Rotational attribute was not reported.",
                    virtualized=dev.is_virtual,
                ),
                model=_field_from_value(
                    dev.model,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Device model string was not reported.",
                    virtualized=dev.is_virtual,
                ),
                vendor=_field_from_value(
                    dev.vendor,
                    source=dev_source,
                    missing_status=AvailabilityStatus.UNAVAILABLE,
                    missing_error="Device vendor string was not reported.",
                    virtualized=dev.is_virtual,
                ),
                is_virtual=dev.is_virtual,
            )
        )

    if not is_linux:
        return StorageInfo(
            device_count=HardwareField(
                value=None,
                source=source,
                status=missing_status,
                error="Linux storage inspection is unsupported on this OS.",
            ),
            has_nvme=HardwareField(
                value=None,
                source=source,
                status=missing_status,
                error="Linux storage inspection is unsupported on this OS.",
            ),
            has_sata=HardwareField(
                value=None,
                source=source,
                status=missing_status,
                error="Linux storage inspection is unsupported on this OS.",
            ),
            devices=(),
            notes=_normalize_notes(data.notes),
        )

    known_transports = [d.transport for d in data.devices if d.transport is not None]
    has_nvme_val = any(t == "nvme" for t in known_transports) if data.devices else False
    has_sata_val = any(t in {"sata", "ata"} for t in known_transports) if data.devices else False

    return StorageInfo(
        device_count=HardwareField(
            value=len(normalized),
            source=source,
            status=AvailabilityStatus.AVAILABLE,
            unit="devices",
        ),
        has_nvme=HardwareField(
            value=has_nvme_val if (known_transports or not data.devices) else None,
            source=source,
            status=AvailabilityStatus.AVAILABLE if (known_transports or not data.devices) else AvailabilityStatus.UNKNOWN,
            error=None if (known_transports or not data.devices) else "Storage transport could not be determined for detected devices.",
        ),
        has_sata=HardwareField(
            value=has_sata_val if (known_transports or not data.devices) else None,
            source=source,
            status=AvailabilityStatus.AVAILABLE if (known_transports or not data.devices) else AvailabilityStatus.UNKNOWN,
            error=None if (known_transports or not data.devices) else "Storage transport could not be determined for detected devices.",
        ),
        devices=tuple(normalized),
        notes=_normalize_notes(data.notes),
    )


def _dmi_to_field(reading: DMIFieldReading) -> HardwareField:
    return HardwareField(
        value=reading.value,
        source=reading.source,
        status=_map_status(reading.status),
        error=reading.error,
    )


def normalize_motherboard(data: DMICollectorData) -> MotherboardInfo:
    """Normalize DMI motherboard readings into MotherboardInfo."""
    return MotherboardInfo(
        board_vendor=_dmi_to_field(data.board_vendor),
        board_name=_dmi_to_field(data.board_name),
        board_version=_dmi_to_field(data.board_version),
        system_vendor=_dmi_to_field(data.sys_vendor),
        product_name=_dmi_to_field(data.product_name),
        notes=_normalize_notes(data.notes),
    )


def normalize_bios(data: DMICollectorData) -> BIOSInfo:
    """Normalize DMI BIOS readings into BIOSInfo."""
    return BIOSInfo(
        bios_vendor=_dmi_to_field(data.bios_vendor),
        bios_version=_dmi_to_field(data.bios_version),
        bios_date=_dmi_to_field(data.bios_date),
        notes=_normalize_notes(data.notes),
    )


def normalize_os(data: OSCollectorData) -> OSInfo:
    """Normalize OS and kernel details into OSInfo."""
    os_source = "/etc/os-release" if "/etc/os-release" in data.sources else "uname"
    return OSInfo(
        os_name=_field_from_value(data.os_name, source=os_source, missing_error="OS name not reported."),
        os_id=_field_from_value(data.os_id, source="/etc/os-release", missing_error="OS ID not reported."),
        os_version=_field_from_value(data.os_version, source="/etc/os-release", missing_error="OS version not reported."),
        kernel_name=_field_from_value(data.kernel_name, source="uname", missing_error="Kernel name not reported."),
        kernel_release=_field_from_value(data.kernel_release, source="uname", missing_error="Kernel release not reported."),
        architecture=_field_from_value(data.architecture, source="uname", missing_error="Architecture not reported."),
        hostname=_field_from_value(data.hostname, source="uname", missing_error="Hostname not reported."),
        is_wsl2=HardwareField(
            value=data.is_wsl2,
            source="/proc/version, uname",
            status=AvailabilityStatus.AVAILABLE,
        ),
        notes=_normalize_notes(data.notes),
    )


def inspect_cpu(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> CPUInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    supported = environment.is_linux or environment.is_windows
    return normalize_cpu(
        collect_cpu(cfg, env=environment, runner=runner),
        is_linux=supported,
    )


def inspect_memory(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> MemoryInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    supported = environment.is_linux or environment.is_windows
    return normalize_memory(
        collect_memory(cfg, env=environment, runner=runner),
        is_linux=supported,
    )


def inspect_gpu(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> GPUInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    supported = environment.is_linux or environment.is_windows
    return normalize_gpu(
        collect_gpu(cfg, env=environment, runner=runner),
        is_linux=supported,
        is_windows=environment.is_windows,
    )


def inspect_storage(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> StorageInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    supported = environment.is_linux or environment.is_windows
    return normalize_storage(
        collect_storage(cfg, env=environment, runner=runner),
        is_linux=supported,
    )


def inspect_motherboard(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
) -> MotherboardInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    return normalize_motherboard(collect_dmi(cfg, env=environment))


def inspect_bios(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
) -> BIOSInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    return normalize_bios(collect_dmi(cfg, env=environment))


def inspect_os(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
) -> OSInfo:
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    return normalize_os(collect_os(cfg, env=environment))


def inspect_system_summary(
    config: AppConfig | None = None,
    *,
    env: EnvironmentInfo | None = None,
    runner: CommandRunner | None = None,
) -> SystemSummary:
    """Run all domain hardware and OS inspections and return a unified SystemSummary."""
    cfg = config or AppConfig()
    environment = env or detect_environment(cfg)
    dmi_raw = collect_dmi(cfg, env=environment)
    return SystemSummary(
        environment_label=environment.environment_label,
        is_wsl2=environment.is_wsl2,
        os_info=normalize_os(collect_os(cfg, env=environment)),
        cpu=inspect_cpu(cfg, env=environment, runner=runner),
        memory=inspect_memory(cfg, env=environment, runner=runner),
        gpu=inspect_gpu(cfg, env=environment, runner=runner),
        storage=inspect_storage(cfg, env=environment, runner=runner),
        motherboard=normalize_motherboard(dmi_raw),
        bios=normalize_bios(dmi_raw),
    )
