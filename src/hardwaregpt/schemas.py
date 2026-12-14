"""Validated structured schemas for HardwareGPT hardware inspection records."""

from __future__ import annotations

import json
from dataclasses import dataclass, is_dataclass
from enum import StrEnum
from typing import Any


class AvailabilityStatus(StrEnum):
    """Explicit availability states for every hardware field."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    PERMISSION_REQUIRED = "permission_required"
    UNSUPPORTED = "unsupported"
    VIRTUALIZED = "virtualized"
    UNKNOWN = "unknown"


_MISSING_VALUE_STATUSES = frozenset(
    {
        AvailabilityStatus.UNAVAILABLE,
        AvailabilityStatus.PERMISSION_REQUIRED,
        AvailabilityStatus.UNSUPPORTED,
        AvailabilityStatus.UNKNOWN,
    }
)


@dataclass(frozen=True)
class HardwareField:
    """Validated single hardware measurement or attribute."""

    value: Any
    source: str
    status: AvailabilityStatus
    unit: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, AvailabilityStatus):
            object.__setattr__(self, "status", AvailabilityStatus(self.status))
        if not self.source or not self.source.strip():
            raise ValueError("HardwareField.source must be a non-empty string.")
        if self.status == AvailabilityStatus.AVAILABLE and self.value is None:
            raise ValueError("An 'available' HardwareField must have a non-None value.")
        if self.status in _MISSING_VALUE_STATUSES and self.value is not None:
            raise ValueError(
                f"A {self.status.value!r} HardwareField must have value=None, got {self.value!r}."
            )

    @property
    def is_available(self) -> bool:
        return self.status == AvailabilityStatus.AVAILABLE and self.value is not None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "value": self.value,
            "source": self.source,
            "status": self.status.value,
        }
        if self.unit is not None:
            payload["unit"] = self.unit
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class HardwareNote:
    """Structured diagnostic or limitation note."""

    source: str
    status: AvailabilityStatus
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.status, AvailabilityStatus):
            object.__setattr__(self, "status", AvailabilityStatus(self.status))


@dataclass(frozen=True)
class CPUInfo:
    """Normalized CPU inspection result."""

    model_name: HardwareField
    vendor_id: HardwareField
    architecture: HardwareField
    physical_cores: HardwareField
    logical_processors: HardwareField
    sockets: HardwareField
    threads_per_core: HardwareField
    current_mhz: HardwareField
    max_mhz: HardwareField
    virtualized: HardwareField
    hypervisor_vendor: HardwareField
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class MemorySlotInfo:
    """Normalized physical memory slot entry."""

    locator: str | None
    populated: bool
    size_bytes: int | None = None
    size_gib: float | None = None
    memory_type: str | None = None
    speed_mts: int | None = None
    manufacturer: str | None = None


@dataclass(frozen=True)
class MemoryInfo:
    """Normalized RAM inspection result."""

    memory_total_bytes: HardwareField
    memory_total_gib: HardwareField
    memory_available_bytes: HardwareField
    memory_available_gib: HardwareField
    memory_free_bytes: HardwareField
    swap_total_bytes: HardwareField
    swap_free_bytes: HardwareField
    memory_slots: HardwareField
    memory_slots_occupied: HardwareField
    memory_max_capacity_bytes: HardwareField
    memory_max_capacity_gib: HardwareField
    ram_upgradeable: HardwareField
    slots: tuple[MemorySlotInfo, ...] = ()
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Normalized GPU or display device entry."""

    name: HardwareField
    vendor: HardwareField
    driver: HardwareField
    pci_slot: HardwareField
    vram_bytes: HardwareField
    vram_gib: HardwareField
    driver_version: HardwareField
    is_virtual: bool


@dataclass(frozen=True)
class GPUInfo:
    """Normalized GPU inspection result."""

    gpu_count: HardwareField
    wsl_dxg_present: HardwareField
    devices: tuple[GPUDeviceInfo, ...] = ()
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class StorageDeviceInfo:
    """Normalized block storage device entry."""

    name: HardwareField
    size_bytes: HardwareField
    size_gb: HardwareField
    size_gib: HardwareField
    transport: HardwareField
    media_type: HardwareField
    rotational: HardwareField
    model: HardwareField
    vendor: HardwareField
    is_virtual: bool


@dataclass(frozen=True)
class StorageInfo:
    """Normalized storage inspection result."""

    device_count: HardwareField
    has_nvme: HardwareField
    has_sata: HardwareField
    devices: tuple[StorageDeviceInfo, ...] = ()
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class MotherboardInfo:
    """Normalized motherboard inspection result."""

    board_vendor: HardwareField
    board_name: HardwareField
    board_version: HardwareField
    system_vendor: HardwareField
    product_name: HardwareField
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class BIOSInfo:
    """Normalized BIOS/UEFI inspection result."""

    bios_vendor: HardwareField
    bios_version: HardwareField
    bios_date: HardwareField
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class OSInfo:
    """Normalized operating system and kernel inspection result."""

    os_name: HardwareField
    os_id: HardwareField
    os_version: HardwareField
    kernel_name: HardwareField
    kernel_release: HardwareField
    architecture: HardwareField
    hostname: HardwareField
    is_wsl2: HardwareField
    notes: tuple[HardwareNote, ...] = ()


@dataclass(frozen=True)
class SystemSummary:
    """Combined normalized hardware and OS inspection summary."""

    environment_label: str
    is_wsl2: bool
    os_info: OSInfo
    cpu: CPUInfo
    memory: MemoryInfo
    gpu: GPUInfo
    storage: StorageInfo
    motherboard: MotherboardInfo
    bios: BIOSInfo


def serialize_structure(obj: Any) -> Any:
    """Convert structured schema dataclasses into JSON-safe dictionaries and lists."""
    if isinstance(obj, HardwareField):
        return obj.to_dict()
    if isinstance(obj, AvailabilityStatus):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            field_name: serialize_structure(getattr(obj, field_name))
            for field_name in obj.__dataclass_fields__
        }
    if isinstance(obj, (list, tuple)):
        return [serialize_structure(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): serialize_structure(v) for k, v in obj.items()}
    return obj


def to_json(obj: Any, *, indent: int = 2) -> str:
    """Serialize structured schema objects to a JSON string."""
    return json.dumps(serialize_structure(obj), indent=indent)
