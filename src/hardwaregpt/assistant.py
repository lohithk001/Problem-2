"""Deterministic question routing and grounded answer generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from hardwaregpt.collectors import CommandRunner
from hardwaregpt.config import AppConfig, EnvironmentInfo, detect_environment
from hardwaregpt.llm import (
    LLMError,
    LLMProvider,
    answer_with_llm,
    create_llm_provider,
    select_tools_with_llm,
    validate_llm_answer,
)
from hardwaregpt.schemas import (
    AvailabilityStatus,
    BIOSInfo,
    CPUInfo,
    GPUInfo,
    HardwareField,
    MemoryInfo,
    MotherboardInfo,
    OSInfo,
    StorageInfo,
    SystemSummary,
)
from hardwaregpt.tool_registry import (
    ToolExecutionResult,
    ToolRegistry,
    create_default_registry,
)

# Phrases that disambiguate video/storage terminology from system RAM.
_VRAM_PATTERN = re.compile(r"\b(vram|video\s+memory|gpu\s+memory|graphics\s+memory)\b", re.I)
_SUMMARY_PATTERN = re.compile(
    r"\b(system\s+summary|hardware\s+summary|all\s+hardware|full\s+specs|overall\s+specs|specs|overview|everything\s+about\s+my\s+(?:hardware|machine|pc|system))\b",
    re.I,
)
_CPU_PATTERN = re.compile(
    r"\b(cpu|processor|cores?|threads?|hyperthreading|smt|clock\s+speed|ghz|mhz|lscpu|cpuinfo)\b",
    re.I,
)
_MEM_PATTERN = re.compile(
    r"\b(ram|memory|meminfo|dimm|dimms|memory\s+slots?|ram\s+slots?|swap|upgrade\s+(?:my\s+)?ram|upgrade\s+memory)\b",
    re.I,
)
_GPU_PATTERN = re.compile(
    r"\b(gpu|gpus|graphics|video\s+card|display\s+adapter|vga|nvidia|radeon|geforce|rtx|gtx|vram|lspci|drm)\b",
    re.I,
)
_STORAGE_PATTERN = re.compile(
    r"\b(storage|disk|disks|drive|drives|ssd|hdd|nvme|sata|hard\s+drive|block\s+device|lsblk)\b",
    re.I,
)
_MOTHERBOARD_PATTERN = re.compile(
    r"\b(motherboard|mainboard|mobo|baseboard|board\s+model|system\s+board)\b",
    re.I,
)
_BIOS_PATTERN = re.compile(r"\b(bios|uefi|firmware\s+version)\b", re.I)
_OS_PATTERN = re.compile(
    r"\b(os|operating\s+system|distro|distribution|ubuntu|linux\s+version|kernel|uname|wsl|wsl2|hostname)\b",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    """Result of deterministic question-to-tool routing."""

    tool_names: tuple[str, ...]
    intent: str
    matched_deterministically: bool
    reason: str


@dataclass(frozen=True)
class AssistantResponse:
    """Structured assistant response with provenance and answer mode."""

    answer: str
    tools_executed: tuple[str, ...]
    sources: tuple[str, ...]
    answer_mode: str  # "Direct system inspection" | "Derived calculation" | "Direct system inspection + Derived calculation" | "Unavailable"
    route: RouteDecision


def _classify_memory_intent(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(upgrade|upgradeable|expand|add\s+more|max\s+capacity|maximum)\b", lower):
        return "memory_upgrade"
    if re.search(r"\b(slots?|dimms?|occupied|sticks?)\b", lower):
        return "memory_slots"
    if re.search(r"\b(available|free|left|remaining|unused)\b", lower):
        return "memory_available"
    return "memory_total"


def _classify_cpu_intent(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(cores?|threads?|sockets?|hyperthreading|smt)\b", lower):
        return "cpu_cores"
    return "cpu_overview"


def _classify_storage_intent(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(increase|upgrade|expand|add|space|slots?|bays?)\b", lower):
        return "storage_upgrade"
    if re.search(r"\b(nvme|sata|type|interface|bus|rotational)\b", lower):
        return "storage_type"
    return "storage_overview"


def _classify_gpu_intent(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(space|slots?|upgrade|add|install|expand|pcie)\b", lower):
        return "gpu_upgrade"
    return "gpu"


def route_question(question: str) -> RouteDecision:
    """Deterministically map common hardware questions to approved tools."""
    cleaned = question.strip()
    if not cleaned:
        return RouteDecision(
            tool_names=(),
            intent="empty",
            matched_deterministically=False,
            reason="Empty question.",
        )

    if _SUMMARY_PATTERN.search(cleaned):
        return RouteDecision(
            tool_names=("get_system_summary",),
            intent="summary",
            matched_deterministically=True,
            reason="Matched overall system summary keywords.",
        )

    # Mask VRAM phrasing before checking system memory keywords so "video memory" maps to GPU.
    text_for_mem = _VRAM_PATTERN.sub(" ", cleaned)

    tools: list[str] = []
    intents: list[str] = []

    if _CPU_PATTERN.search(cleaned):
        tools.append("get_cpu_info")
        intents.append(_classify_cpu_intent(cleaned))
    if _MEM_PATTERN.search(text_for_mem):
        tools.append("get_memory_info")
        intents.append(_classify_memory_intent(cleaned))
    if _GPU_PATTERN.search(cleaned):
        tools.append("get_gpu_info")
        intents.append(_classify_gpu_intent(cleaned))
    if _STORAGE_PATTERN.search(cleaned):
        tools.append("get_storage_info")
        intents.append(_classify_storage_intent(cleaned))
    if _MOTHERBOARD_PATTERN.search(cleaned):
        tools.append("get_motherboard_info")
        intents.append("motherboard")
    if _BIOS_PATTERN.search(cleaned):
        tools.append("get_bios_info")
        intents.append("bios")
    if _OS_PATTERN.search(cleaned):
        tools.append("get_os_info")
        intents.append("os")

    if not tools:
        return RouteDecision(
            tool_names=(),
            intent="unmatched",
            matched_deterministically=False,
            reason="No deterministic hardware keyword match.",
        )

    intent = intents[0] if len(intents) == 1 else "multi"
    return RouteDecision(
        tool_names=tuple(tools),
        intent=intent,
        matched_deterministically=True,
        reason=f"Matched deterministic keywords for {', '.join(tools)}.",
    )


def _explain_missing_field(label: str, field: HardwareField, *, is_wsl2: bool = False) -> str:
    status = field.status
    if status == AvailabilityStatus.PERMISSION_REQUIRED:
        detail = field.error or "Elevated permissions are required to access this source."
        return (
            f"I cannot determine {label} with current unprivileged access ({field.source}). "
            f"{detail} Elevated permissions (such as running the inspection utility with SMBIOS/DMI read access) would be required."
        )
    if status == AvailabilityStatus.VIRTUALIZED:
        detail = field.error or "This environment exposes virtualized hardware only."
        wsl_hint = " Under WSL2, physical host SMBIOS/motherboard/BIOS details are not exposed." if is_wsl2 else ""
        return f"I cannot determine {label} in this environment ({field.source}). {detail}{wsl_hint}"
    if status == AvailabilityStatus.UNSUPPORTED:
        detail = field.error or "The required inspection utility or interface is not supported or installed."
        return f"I cannot determine {label} because the source ({field.source}) is unsupported or missing. {detail}"
    detail = field.error or "The system did not report this value."
    return f"I cannot determine {label} from the available system information ({field.source}). {detail}"


def _collect_sources(results: Sequence[ToolExecutionResult]) -> tuple[str, ...]:
    sources: list[str] = []

    def add_src(src: str | None) -> None:
        if not src:
            return
        for part in src.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in sources:
                sources.append(cleaned)

    def walk(obj: object) -> None:
        if isinstance(obj, HardwareField):
            if obj.value is not None:
                add_src(obj.source)
            return
        if hasattr(obj, "__dataclass_fields__"):
            for fname in obj.__dataclass_fields__:
                walk(getattr(obj, fname))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item)

    for res in results:
        if res.ok and res.data is not None:
            walk(res.data)
    return tuple(sources)


def _format_cpu_answer(cpu: CPUInfo, intent: str, *, is_wsl2: bool) -> tuple[str, str]:
    lines: list[str] = []
    if intent == "cpu_cores":
        if cpu.physical_cores.is_available and cpu.logical_processors.is_available:
            model_note = f" on your {cpu.model_name.value}" if cpu.model_name.is_available else ""
            lines.append(
                f"Your system has {cpu.physical_cores.value} physical cores and "
                f"{cpu.logical_processors.value} logical processors (threads){model_note}."
            )
        elif cpu.logical_processors.is_available:
            lines.append(
                f"Your system reports {cpu.logical_processors.value} logical processors (threads). "
                + _explain_missing_field("physical core count", cpu.physical_cores, is_wsl2=is_wsl2)
            )
        else:
            lines.append(_explain_missing_field("CPU core and thread counts", cpu.logical_processors, is_wsl2=is_wsl2))
    else:
        if cpu.model_name.is_available:
            summary_bits: list[str] = []
            if cpu.architecture.is_available:
                summary_bits.append(str(cpu.architecture.value))
            if cpu.physical_cores.is_available and cpu.logical_processors.is_available:
                summary_bits.append(
                    f"{cpu.physical_cores.value} physical cores / {cpu.logical_processors.value} threads"
                )
            elif cpu.logical_processors.is_available:
                summary_bits.append(f"{cpu.logical_processors.value} logical threads")
            if cpu.max_mhz.is_available:
                summary_bits.append(f"up to {cpu.max_mhz.value} MHz")
            elif cpu.current_mhz.is_available:
                summary_bits.append(f"{cpu.current_mhz.value} MHz")
            suffix = f" ({', '.join(summary_bits)})" if summary_bits else ""
            lines.append(f"Your system reports {cpu.model_name.value}{suffix}.")
        else:
            lines.append(_explain_missing_field("the CPU model", cpu.model_name, is_wsl2=is_wsl2))

    if cpu.virtualized.is_available and cpu.virtualized.value is True:
        hv = (
            f" ({cpu.hypervisor_vendor.value})"
            if cpu.hypervisor_vendor.is_available
            else (" (WSL2 VM)" if is_wsl2 else "")
        )
        lines.append(f"Note: Running under a hypervisor{hv}; core counts reflect the VM allocation.")

    return "\n".join(lines), "Direct system inspection"


def _format_memory_answer(mem: MemoryInfo, intent: str, *, is_wsl2: bool) -> tuple[str, str]:
    lines: list[str] = []
    mode = "Direct system inspection"

    if intent == "memory_available":
        if mem.memory_available_gib.is_available:
            lines.append(
                f"You currently have {mem.memory_available_gib.value} GiB "
                f"({mem.memory_available_bytes.value:,} bytes) of memory available"
                + (
                    f" out of {mem.memory_total_gib.value} GiB total."
                    if mem.memory_total_gib.is_available
                    else "."
                )
            )
            if is_wsl2:
                lines.append("Note: Under WSL2, this reflects memory allocated to the Linux VM.")
            mode = "Direct system inspection + Derived calculation"
        else:
            lines.append(_explain_missing_field("available memory", mem.memory_available_bytes, is_wsl2=is_wsl2))
    elif intent == "memory_slots":
        if mem.memory_slots.is_available and mem.memory_slots_occupied.is_available:
            lines.append(
                f"Your system has {mem.memory_slots_occupied.value} of "
                f"{mem.memory_slots.value} physical memory slots occupied."
            )
            for slot in mem.slots:
                if slot.populated:
                    parts = [slot.locator or "Slot", f"{slot.size_gib} GiB" if slot.size_gib else "populated"]
                    if slot.memory_type:
                        parts.append(slot.memory_type)
                    if slot.speed_mts:
                        parts.append(f"{slot.speed_mts} MT/s")
                    lines.append("  - " + " | ".join(parts))
        else:
            lines.append(_explain_missing_field("occupied RAM slots", mem.memory_slots, is_wsl2=is_wsl2))
    elif intent == "memory_upgrade":
        if mem.ram_upgradeable.is_available:
            total_gib = mem.memory_total_gib.value if mem.memory_total_gib.is_available else None
            occ = mem.memory_slots_occupied.value if mem.memory_slots_occupied.is_available else None
            tot_slots = mem.memory_slots.value if mem.memory_slots.is_available else None
            max_gib = (
                mem.memory_max_capacity_gib.value
                if mem.memory_max_capacity_gib.is_available
                else None
            )
            if mem.ram_upgradeable.value:
                if (
                    total_gib is not None
                    and occ is not None
                    and tot_slots is not None
                    and max_gib is not None
                ):
                    headroom = round(max(0.0, max_gib - total_gib), 2)
                    per_slot = round(max_gib / tot_slots, 2) if tot_slots > 0 else None
                    slot_note = (
                        f" (up to {headroom} GiB additional, ~{per_slot} GiB per slot)"
                        if per_slot is not None
                        else f" (up to {headroom} GiB additional)"
                    )
                    lines.append(
                        f"Yes — you have {total_gib} GiB installed in {occ} of {tot_slots} slots. "
                        f"The board supports up to {max_gib} GiB{slot_note}."
                    )
                else:
                    lines.append("Yes, physical RAM appears upgradeable.")
                    if occ is not None and tot_slots is not None:
                        lines.append(f"Occupied slots: {occ}/{tot_slots}.")
                    if max_gib is not None:
                        lines.append(f"Reported maximum SMBIOS capacity: {max_gib} GiB.")
            else:
                lines.append("No, all physical RAM slots are occupied at reported maximum capacity.")
                if occ is not None and tot_slots is not None:
                    lines.append(f"Occupied slots: {occ}/{tot_slots}.")
                if max_gib is not None:
                    lines.append(f"Reported maximum SMBIOS capacity: {max_gib} GiB.")
            mode = "Direct system inspection + Derived calculation"
        else:
            lines.append(
                _explain_missing_field("whether RAM can be upgraded", mem.ram_upgradeable, is_wsl2=is_wsl2)
            )
            if mem.memory_total_gib.is_available:
                lines.append(f"Currently visible memory in this environment: {mem.memory_total_gib.value} GiB.")
                mode = "Direct system inspection + Derived calculation"
    else:
        if mem.memory_total_gib.is_available:
            avail_part = (
                f", with {mem.memory_available_gib.value} GiB currently available"
                if mem.memory_available_gib.is_available
                else ""
            )
            lines.append(
                f"Your system reports {mem.memory_total_gib.value} GiB "
                f"({mem.memory_total_bytes.value:,} bytes) of total memory{avail_part}."
            )
            if is_wsl2:
                lines.append(
                    "Note: Because this is running in WSL2, this reflects the Linux VM's memory allocation rather than your full physical host RAM."
                )
            mode = "Direct system inspection + Derived calculation"
        else:
            lines.append(_explain_missing_field("installed RAM", mem.memory_total_bytes, is_wsl2=is_wsl2))

    return "\n".join(lines), mode


def _format_gpu_answer(gpu: GPUInfo, intent: str = "gpu", *, is_wsl2: bool) -> tuple[str, str]:
    lines: list[str] = []
    if intent == "gpu_upgrade":
        if is_wsl2:
            lines.append(
                "I cannot determine whether there is physical space or a PCIe slot to add a GPU. "
                "WSL2 only exposes virtualized/paravirtualized display interfaces and hides physical motherboard PCIe slots."
            )
        else:
            lines.append(
                "I cannot determine whether there is empty physical space or an unused PCIe slot for another GPU "
                "from OS inspection (/sys/class/drm, lspci), because Linux only reports currently attached devices."
            )

    if not gpu.gpu_count.is_available:
        lines.append(_explain_missing_field("GPU devices", gpu.gpu_count, is_wsl2=is_wsl2))
        return "\n".join(lines), "Direct system inspection"

    if gpu.gpu_count.value == 0:
        lines.append("No GPU or DRM display devices were detected from the inspected interfaces.")
        return "\n".join(lines), "Direct system inspection"

    physical_gpus = [d for d in gpu.devices if not d.is_virtual]
    if intent != "gpu_upgrade":
        if physical_gpus:
            names = ", ".join(d.name.value or d.vendor.value or "GPU" for d in physical_gpus)
            lines.append(f"Detected physical GPU: {names}.")
        elif is_wsl2:
            lines.append(
                "No direct physical PCI GPU is exposed inside WSL2; only virtualized/paravirtualized graphics interfaces are visible:"
            )
        else:
            lines.append(f"Detected {gpu.gpu_count.value} display device(s):")
    else:
        lines.append(f"Currently visible graphics device(s) ({gpu.gpu_count.value}):")

    for dev in gpu.devices:
        label = dev.name.value or dev.vendor.value or "Display Device"
        extras: list[str] = []
        if dev.driver.is_available or dev.driver.status == AvailabilityStatus.VIRTUALIZED:
            if dev.driver.value:
                extras.append(f"driver={dev.driver.value}")
        if dev.vram_gib.is_available:
            extras.append(f"VRAM={dev.vram_gib.value} GiB")
        if dev.driver_version.is_available:
            extras.append(f"driver_version={dev.driver_version.value}")
        if dev.is_virtual:
            extras.append("virtualized")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"  - {label}{suffix}")

    if is_wsl2 and gpu.wsl_dxg_present.value and not physical_gpus:
        lines.append(
            "Note: WSL2 DirectX paravirtualization (/dev/dxg) is active for GPU compute/WSLg; vendor tools like nvidia-smi are not reporting a dedicated GPU."
        )

    return "\n".join(lines), "Direct system inspection"


def _format_storage_answer(storage: StorageInfo, intent: str, *, is_wsl2: bool) -> tuple[str, str]:
    if not storage.device_count.is_available:
        return _explain_missing_field("storage devices", storage.device_count, is_wsl2=is_wsl2), "Direct system inspection"

    if storage.device_count.value == 0:
        return "No non-virtual-loop block storage devices were detected.", "Direct system inspection"

    lines: list[str] = []
    mode = "Direct system inspection + Derived calculation"

    largest = max(
        storage.devices,
        key=lambda d: d.size_bytes.value if isinstance(d.size_bytes.value, int) else -1,
    )
    largest_name = (
        str(largest.name.value)
        if str(largest.name.value).startswith("PhysicalDrive")
        else f"/dev/{largest.name.value}"
    )
    largest_desc = (
        f"{largest_name} at {largest.size_gib.value} GiB ({largest.size_gb.value} GB)"
        if largest.size_gib.value is not None
        else largest_name
    )

    if intent == "storage_upgrade":
        if is_wsl2:
            lines.append(
                "I cannot determine physical drive bays or M.2/SATA upgrade capacity from inside WSL2, because WSL2 only exposes virtualized disks. "
                f"Your largest visible virtual disk is {largest_desc}."
            )
        else:
            lines.append(
                "I cannot determine whether physical drive bays or M.2/SATA slots are free to increase storage; "
                "Linux block inspection (/sys/block, lsblk) only reports currently attached storage devices."
            )
    elif intent == "storage_type":
        if storage.has_nvme.is_available and storage.has_nvme.value:
            lines.append("Yes, your system reports at least one NVMe storage device.")
        elif storage.has_sata.is_available and storage.has_sata.value:
            lines.append("Your system reports SATA storage (no NVMe device detected).")
        elif storage.has_nvme.status == AvailabilityStatus.UNKNOWN:
            if is_wsl2 and all(dev.is_virtual for dev in storage.devices):
                lines.append(
                    "I cannot determine from inside WSL2 whether your physical host SSD is NVMe or SATA. "
                    "WSL2 exposes storage as virtualized block devices without physical bus transport metadata."
                )
            else:
                lines.append(_explain_missing_field("storage bus type (NVMe vs SATA)", storage.has_nvme, is_wsl2=is_wsl2))
        else:
            lines.append("Neither NVMe nor SATA transport was reported for the detected block devices.")
    else:
        if is_wsl2 and all(dev.is_virtual for dev in storage.devices):
            lines.append(
                f"WSL2 exposes {storage.device_count.value} virtual block device(s); the largest disk is {largest_desc}:"
            )
        else:
            lines.append(f"Detected {storage.device_count.value} storage device(s) (largest: {largest_desc}):")

    ordered_devices = sorted(
        storage.devices,
        key=lambda d: d.size_bytes.value if isinstance(d.size_bytes.value, int) else -1,
        reverse=True,
    )
    for dev in ordered_devices:
        raw_name = str(dev.name.value)
        dev_label = raw_name if raw_name.startswith("PhysicalDrive") else f"/dev/{raw_name}"
        parts = [dev_label]
        if dev.media_type.value:
            parts.append(str(dev.media_type.value))
        elif dev.transport.value:
            parts.append(str(dev.transport.value).upper())
        if dev.size_gb.value is not None:
            parts.append(f"{dev.size_gib.value} GiB ({dev.size_gb.value} GB)")
        if dev.model.value and dev.model.value != dev.media_type.value:
            parts.append(str(dev.model.value))
        if dev.is_virtual and "virtual" not in str(dev.media_type.value or "").lower():
            parts.append("virtualized")
        lines.append("  - " + " | ".join(parts))

    return "\n".join(lines), mode


def _format_motherboard_answer(mobo: MotherboardInfo, *, is_wsl2: bool) -> tuple[str, str]:
    vendor = mobo.board_vendor.value if mobo.board_vendor.is_available else None
    name = mobo.board_name.value if mobo.board_name.is_available else None
    product = mobo.product_name.value if mobo.product_name.is_available else None

    if vendor or name or product:
        parts = [p for p in (vendor, name) if p]
        board_desc = " ".join(parts) if parts else (product or "Unknown")
        line = f"Your system reports motherboard: {board_desc}."
        if mobo.board_version.is_available:
            line += f" (Version: {mobo.board_version.value})"
        return line, "Direct system inspection"

    return _explain_missing_field("the motherboard model", mobo.board_name, is_wsl2=is_wsl2), "Direct system inspection"


def _format_bios_answer(bios: BIOSInfo, *, is_wsl2: bool) -> tuple[str, str]:
    if bios.bios_version.is_available:
        vendor_part = f"{bios.bios_vendor.value} " if bios.bios_vendor.is_available else ""
        date_part = f" (date: {bios.bios_date.value})" if bios.bios_date.is_available else ""
        return (
            f"Your system reports BIOS version: {vendor_part}{bios.bios_version.value}{date_part}.",
            "Direct system inspection",
        )
    return _explain_missing_field("the BIOS version", bios.bios_version, is_wsl2=is_wsl2), "Direct system inspection"


def _format_os_answer(os_info: OSInfo) -> tuple[str, str]:
    parts: list[str] = []
    if os_info.os_name.is_available:
        parts.append(f"OS: {os_info.os_name.value}")
    if os_info.kernel_name.is_available and os_info.kernel_release.is_available:
        parts.append(f"Kernel: {os_info.kernel_name.value} {os_info.kernel_release.value}")
    if os_info.architecture.is_available:
        parts.append(f"Architecture: {os_info.architecture.value}")
    if os_info.is_wsl2.is_available:
        parts.append(f"WSL2: {'Yes' if os_info.is_wsl2.value else 'No'}")
    return (" | ".join(parts) + ".") if parts else "OS details unavailable.", "Direct system inspection"


def _format_summary_answer(summary: SystemSummary) -> tuple[str, str]:
    cpu_text, _ = _format_cpu_answer(summary.cpu, "cpu_overview", is_wsl2=summary.is_wsl2)
    mem_text, _ = _format_memory_answer(summary.memory, "memory_total", is_wsl2=summary.is_wsl2)
    gpu_text, _ = _format_gpu_answer(summary.gpu, "gpu", is_wsl2=summary.is_wsl2)
    sto_text, _ = _format_storage_answer(summary.storage, "storage_overview", is_wsl2=summary.is_wsl2)
    mobo_text, _ = _format_motherboard_answer(summary.motherboard, is_wsl2=summary.is_wsl2)
    bios_text, _ = _format_bios_answer(summary.bios, is_wsl2=summary.is_wsl2)
    os_text, _ = _format_os_answer(summary.os_info)
    return (
        "\n\n".join([os_text, cpu_text, mem_text, gpu_text, sto_text, mobo_text, bios_text]),
        "Direct system inspection + Derived calculation",
    )


def format_grounded_answer(
    results: Sequence[ToolExecutionResult],
    intent: str,
    *,
    is_wsl2: bool = False,
) -> AssistantResponse:
    """Format a plain-language answer strictly from validated tool execution results."""
    sections: list[str] = []
    modes: set[str] = set()
    executed: list[str] = []

    for res in results:
        executed.append(res.tool_name)
        if not res.ok or res.data is None:
            sections.append(f"Tool {res.tool_name} failed: {res.error or 'Unknown error.'}")
            continue

        data = res.data
        if isinstance(data, CPUInfo):
            text, mode = _format_cpu_answer(data, intent, is_wsl2=is_wsl2)
        elif isinstance(data, MemoryInfo):
            text, mode = _format_memory_answer(data, intent, is_wsl2=is_wsl2)
        elif isinstance(data, GPUInfo):
            text, mode = _format_gpu_answer(data, intent, is_wsl2=is_wsl2)
        elif isinstance(data, StorageInfo):
            text, mode = _format_storage_answer(data, intent, is_wsl2=is_wsl2)
        elif isinstance(data, MotherboardInfo):
            text, mode = _format_motherboard_answer(data, is_wsl2=is_wsl2)
        elif isinstance(data, BIOSInfo):
            text, mode = _format_bios_answer(data, is_wsl2=is_wsl2)
        elif isinstance(data, OSInfo):
            text, mode = _format_os_answer(data)
        elif isinstance(data, SystemSummary):
            text, mode = _format_summary_answer(data)
        else:
            text, mode = "Unsupported inspection payload.", "Unavailable"

        sections.append(text)
        modes.add(mode)

    if not sections:
        return AssistantResponse(
            answer=(
                "I could not determine which hardware inspection tool to run offline. "
                "Try asking about CPU, RAM, GPU, storage, motherboard, BIOS, OS, or a system summary."
            ),
            tools_executed=(),
            sources=(),
            answer_mode="Unavailable",
            route=RouteDecision((), intent, False, "No tools executed."),
        )

    if "Direct system inspection + Derived calculation" in modes or len(modes) > 1:
        combined_mode = "Direct system inspection + Derived calculation"
    else:
        combined_mode = next(iter(modes))

    return AssistantResponse(
        answer="\n\n".join(sections),
        tools_executed=tuple(executed),
        sources=_collect_sources(results),
        answer_mode=combined_mode,
        route=RouteDecision(tuple(executed), intent, True, "Formatted from structured results."),
    )


_PRONOUN_OR_ELLIPSIS_RE = re.compile(
    r"\b(it|its|that|they|them|those|this|available|free|upgrade|upgradeable|"
    r"vendor|manufacturer|version|date|driver|speed|mhz|ghz|capacity|size|big|"
    r"virtualized|slots?|occupied|nvme|sata|cores?|threads?|architecture)\b",
    re.I,
)


def _route_with_followup(
    question: str,
    last_tool: str | None,
) -> RouteDecision:
    """Resolve explicit questions first, then resolve follow-ups using active topic."""
    direct = route_question(question)
    if direct.matched_deterministically or not last_tool:
        return direct

    cleaned = question.strip()
    if not _PRONOUN_OR_ELLIPSIS_RE.search(cleaned):
        return direct

    intent_by_tool = {
        "get_cpu_info": _classify_cpu_intent(cleaned),
        "get_memory_info": _classify_memory_intent(cleaned),
        "get_storage_info": _classify_storage_intent(cleaned),
        "get_gpu_info": _classify_gpu_intent(cleaned),
        "get_motherboard_info": "motherboard",
        "get_bios_info": "bios",
        "get_os_info": "os",
        "get_system_summary": "summary",
    }
    intent = intent_by_tool.get(last_tool, "summary")
    return RouteDecision(
        tool_names=(last_tool,),
        intent=intent,
        matched_deterministically=True,
        reason=f"Resolved follow-up against active topic ({last_tool}).",
    )


class HardwareAssistant:
    """Offline-capable hardware Q&A assistant with follow-up context and optional LLM."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        env: EnvironmentInfo | None = None,
        registry: ToolRegistry | None = None,
        runner: CommandRunner | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.env = env or detect_environment(self.config)
        self.registry = registry or create_default_registry()
        self.runner = runner
        if llm_provider is not None:
            self.llm_provider: LLMProvider | None = llm_provider
            self.llm_status = llm_provider.label
        else:
            self.llm_provider, self.llm_status = create_llm_provider(self.config)

        self.history: list[dict[str, str]] = []
        self.last_tool: str | None = None
        self._tool_cache: dict[str, ToolExecutionResult] = {}

    def reset_context(self) -> None:
        """Clear conversation history, active topic, and cached tool results."""
        self.history.clear()
        self.last_tool = None
        self._tool_cache.clear()

    def _execute_or_reuse(self, tool_name: str) -> ToolExecutionResult:
        if tool_name in self._tool_cache:
            return self._tool_cache[tool_name]
        res = self.registry.execute(
            tool_name,
            config=self.config,
            env=self.env,
            runner=self.runner,
        )
        if res.ok:
            self._tool_cache[tool_name] = res
        return res

    def _record_turn(self, question: str, response: AssistantResponse) -> None:
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": response.answer})
        if len(self.history) > 12:
            self.history = self.history[-12:]
        if len(response.tools_executed) == 1:
            self.last_tool = response.tools_executed[0]
        elif response.tools_executed:
            self.last_tool = response.tools_executed[-1]

    def _ask_via_llm(self, question: str, decision: RouteDecision) -> AssistantResponse:
        assert self.llm_provider is not None
        declarations = self.registry.list_declarations()
        try:
            raw_calls = select_tools_with_llm(
                self.llm_provider,
                question,
                declarations,
                conversation_context=self.history,
            )
        except LLMError as exc:
            return AssistantResponse(
                answer=(
                    f"LLM tool selection failed ({exc}). "
                    "In offline mode, try asking directly about CPU, RAM, GPU, storage, motherboard, BIOS, or OS."
                ),
                tools_executed=(),
                sources=(),
                answer_mode="Unavailable",
                route=decision,
            )

        results: list[ToolExecutionResult] = []
        rejected_notes: list[str] = []
        seen_tools: set[str] = set()
        for call in raw_calls:
            name = call.get("name") if isinstance(call, dict) else None
            args = call.get("arguments") if isinstance(call, dict) else None
            if isinstance(name, str) and name in self._tool_cache and not args:
                res = self._tool_cache[name]
            else:
                res = self.registry.execute_untrusted_call(
                    call,
                    config=self.config,
                    env=self.env,
                    runner=self.runner,
                )
            if not res.ok:
                rejected_notes.append(f"{res.tool_name}: {res.error}")
                continue
            if not args:
                self._tool_cache[res.tool_name] = res
            if res.tool_name not in seen_tools:
                seen_tools.add(res.tool_name)
                results.append(res)

        if not results:
            detail = (
                f" Rejected invalid tool request(s): {'; '.join(rejected_notes)}."
                if rejected_notes
                else ""
            )
            return AssistantResponse(
                answer=(
                    "No approved hardware inspection tools were selected for that question."
                    + detail
                ),
                tools_executed=(),
                sources=(),
                answer_mode="Unavailable",
                route=decision,
            )

        executed_names = tuple(r.tool_name for r in results)
        llm_route = RouteDecision(
            tool_names=executed_names,
            intent="llm_selected",
            matched_deterministically=False,
            reason=f"Selected by {self.llm_provider.label} and validated by ToolRegistry.",
        )

        try:
            llm_text = answer_with_llm(
                self.llm_provider,
                question,
                results,
                declarations,
                conversation_context=self.history,
                is_wsl2=self.env.is_wsl2,
            )
            valid, reason = validate_llm_answer(llm_text, results)
            if valid:
                return AssistantResponse(
                    answer=llm_text,
                    tools_executed=executed_names,
                    sources=_collect_sources(results),
                    answer_mode="LLM interpretation",
                    route=llm_route,
                )
            fallback = format_grounded_answer(results, "summary", is_wsl2=self.env.is_wsl2)
            return AssistantResponse(
                answer=(
                    f"{fallback.answer}\n\n"
                    f"(Note: Fell back to direct inspection formatting because LLM output failed evidence check: {reason})"
                ),
                tools_executed=fallback.tools_executed,
                sources=fallback.sources,
                answer_mode=fallback.answer_mode,
                route=llm_route,
            )
        except LLMError as exc:
            fallback = format_grounded_answer(results, "summary", is_wsl2=self.env.is_wsl2)
            return AssistantResponse(
                answer=(
                    f"{fallback.answer}\n\n"
                    f"(Note: LLM interpretation unavailable ({exc}); showing direct inspection results.)"
                ),
                tools_executed=fallback.tools_executed,
                sources=fallback.sources,
                answer_mode=fallback.answer_mode,
                route=llm_route,
            )

    def ask(self, question: str) -> AssistantResponse:
        """Route a user question (using follow-up context), run tools, and answer."""
        decision = _route_with_followup(question, self.last_tool)
        if not decision.tool_names:
            if self.llm_provider is not None and question.strip():
                response = self._ask_via_llm(question, decision)
                self._record_turn(question, response)
                return response
            response = AssistantResponse(
                answer=(
                    "I could not map that question deterministically in offline mode. "
                    "You can ask about your CPU, RAM/slots, GPU, storage (NVMe/SATA), "
                    "motherboard, BIOS, OS/WSL2, or ask for a full system summary."
                ),
                tools_executed=(),
                sources=(),
                answer_mode="Unavailable",
                route=decision,
            )
            self._record_turn(question, response)
            return response

        results = [self._execute_or_reuse(tool_name) for tool_name in decision.tool_names]
        formatted = format_grounded_answer(
            results,
            decision.intent,
            is_wsl2=self.env.is_wsl2,
        )

        llm_fallback_note = ""
        if self.llm_provider is not None:
            try:
                llm_text = answer_with_llm(
                    self.llm_provider,
                    question,
                    results,
                    self.registry.list_declarations(),
                    conversation_context=self.history,
                    is_wsl2=self.env.is_wsl2,
                )
                valid, reason = validate_llm_answer(llm_text, results)
                if valid:
                    response = AssistantResponse(
                        answer=llm_text,
                        tools_executed=formatted.tools_executed,
                        sources=formatted.sources,
                        answer_mode=f"LLM interpretation ({self.llm_provider.label})",
                        route=decision,
                    )
                    self._record_turn(question, response)
                    return response
                llm_fallback_note = (
                    f"\n\n(Note: LLM output did not pass evidence check ({reason}); showing direct inspection.)"
                )
            except LLMError as exc:
                llm_fallback_note = f"\n\n(Note: LLM fallback used direct inspection ({exc}).)"

        response = AssistantResponse(
            answer=formatted.answer + llm_fallback_note,
            tools_executed=formatted.tools_executed,
            sources=formatted.sources,
            answer_mode=formatted.answer_mode,
            route=decision,
        )
        self._record_turn(question, response)
        return response
