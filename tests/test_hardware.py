"""Unit tests for Phase 3 schemas, validation invariants, and normalisation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hardwaregpt.collectors import (
    CommandResult,
    MemoryCollectorData,
    MemorySlotData,
)
from hardwaregpt.config import AppConfig, detect_environment
from hardwaregpt.hardware import (
    inspect_bios,
    inspect_cpu,
    inspect_memory,
    inspect_motherboard,
    inspect_storage,
    inspect_system_summary,
    normalize_memory,
)
from hardwaregpt.schemas import AvailabilityStatus, HardwareField, serialize_structure, to_json


class TestSchemaValidation(unittest.TestCase):
    def test_available_field_requires_non_none_value(self) -> None:
        with self.assertRaises(ValueError):
            HardwareField(
                value=None,
                source="/proc/meminfo",
                status=AvailabilityStatus.AVAILABLE,
            )

    def test_missing_statuses_require_none_value(self) -> None:
        for status in (
            AvailabilityStatus.UNAVAILABLE,
            AvailabilityStatus.PERMISSION_REQUIRED,
            AvailabilityStatus.UNSUPPORTED,
            AvailabilityStatus.UNKNOWN,
        ):
            with self.assertRaises(ValueError):
                HardwareField(value=0, source="dmidecode", status=status)

    def test_virtualized_allows_none_or_virtual_label(self) -> None:
        hidden = HardwareField(
            value=None,
            source="/sys/class/dmi/id/board_name",
            status=AvailabilityStatus.VIRTUALIZED,
            error="Not exposed in WSL2",
        )
        exposed = HardwareField(
            value="Virtual Disk",
            source="/sys/block",
            status=AvailabilityStatus.VIRTUALIZED,
        )
        self.assertIsNone(hidden.value)
        self.assertEqual(exposed.value, "Virtual Disk")


class TestNormalisation(unittest.TestCase):
    def test_memory_normalisation_and_upgradeability_logic(self) -> None:
        raw_perm_denied = MemoryCollectorData(
            total_bytes=16 * 1024**3,
            available_bytes=10 * 1024**3,
            dmidecode_status="permission_required",
            dmidecode_error="/dev/mem: Permission denied",
            sources=("/proc/meminfo",),
        )
        norm_perm = normalize_memory(raw_perm_denied)
        self.assertEqual(norm_perm.memory_total_bytes.value, 16 * 1024**3)
        self.assertEqual(norm_perm.memory_total_gib.value, 16.0)
        self.assertEqual(norm_perm.memory_total_gib.unit, "GiB")
        self.assertIsNone(norm_perm.memory_slots.value)
        self.assertEqual(norm_perm.memory_slots.status, AvailabilityStatus.PERMISSION_REQUIRED)
        self.assertIsNone(norm_perm.ram_upgradeable.value)
        self.assertEqual(norm_perm.ram_upgradeable.status, AvailabilityStatus.PERMISSION_REQUIRED)

        raw_free_slot = MemoryCollectorData(
            total_bytes=16 * 1024**3,
            available_bytes=12 * 1024**3,
            total_slots=2,
            occupied_slots=1,
            max_capacity_bytes=64 * 1024**3,
            slots=(
                MemorySlotData(locator="DIMM_A1", size_bytes=16 * 1024**3, populated=True),
                MemorySlotData(locator="DIMM_B1", populated=False),
            ),
            dmidecode_status="available",
            sources=("/proc/meminfo", "dmidecode"),
        )
        norm_free = normalize_memory(raw_free_slot)
        self.assertTrue(norm_free.ram_upgradeable.value)
        self.assertEqual(norm_free.memory_slots.value, 2)
        self.assertEqual(norm_free.memory_slots_occupied.value, 1)
        self.assertEqual(norm_free.memory_max_capacity_gib.value, 64.0)

        raw_maxed_out = MemoryCollectorData(
            total_bytes=64 * 1024**3,
            total_slots=2,
            occupied_slots=2,
            max_capacity_bytes=64 * 1024**3,
            slots=(
                MemorySlotData(locator="DIMM_A1", size_bytes=32 * 1024**3, populated=True),
                MemorySlotData(locator="DIMM_B1", size_bytes=32 * 1024**3, populated=True),
            ),
            dmidecode_status="available",
            sources=("/proc/meminfo", "dmidecode"),
        )
        norm_maxed = normalize_memory(raw_maxed_out)
        self.assertFalse(norm_maxed.ram_upgradeable.value)

    def test_end_to_end_system_summary_wsl2_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root = root / "proc"
            sys_root = root / "sys"
            etc_root = root / "etc"
            dev_root = root / "dev"
            proc_root.mkdir()
            sys_root.mkdir()
            etc_root.mkdir()
            dev_root.mkdir()

            (proc_root / "version").write_text(
                "Linux version 5.15.167.4-microsoft-standard-WSL2 (gcc)",
                encoding="utf-8",
            )
            (etc_root / "os-release").write_text(
                'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n',
                encoding="utf-8",
            )
            (proc_root / "cpuinfo").write_text(
                "processor\t: 0\nmodel name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz\nphysical id\t: 0\ncore id\t: 0\nflags\t: hypervisor\n",
                encoding="utf-8",
            )
            (proc_root / "meminfo").write_text(
                "MemTotal:       4194304 kB\nMemAvailable:   3145728 kB\n",
                encoding="utf-8",
            )
            (dev_root / "dxg").write_text("", encoding="utf-8")

            nvme = sys_root / "block" / "nvme0n1"
            (nvme / "queue").mkdir(parents=True)
            (nvme / "device").mkdir(parents=True)
            (nvme / "size").write_text("1000000000\n", encoding="utf-8")
            (nvme / "queue" / "rotational").write_text("0\n", encoding="utf-8")

            cfg = AppConfig(
                proc_root=proc_root,
                sys_root=sys_root,
                etc_root=etc_root,
                dev_root=dev_root,
            )
            env = detect_environment(
                cfg,
                system_override="Linux",
                release_override="5.15.167.4-microsoft-standard-WSL2",
            )
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")

            summary = inspect_system_summary(cfg, env=env, runner=fake_runner)
            self.assertTrue(summary.is_wsl2)
            self.assertEqual(summary.memory.memory_total_gib.value, 4.0)
            self.assertEqual(summary.memory.memory_slots.status, AvailabilityStatus.VIRTUALIZED)
            self.assertEqual(summary.motherboard.board_name.status, AvailabilityStatus.VIRTUALIZED)
            self.assertEqual(summary.bios.bios_version.status, AvailabilityStatus.VIRTUALIZED)
            self.assertTrue(summary.storage.has_nvme.value)
            self.assertFalse(summary.storage.has_sata.value)

            serialized = json.loads(to_json(summary))
            self.assertEqual(serialized["memory"]["memory_total_gib"]["unit"], "GiB")
            self.assertEqual(serialized["motherboard"]["board_name"]["status"], "virtualized")
            self.assertIsNone(serialized["motherboard"]["board_name"]["value"])
            self.assertEqual(
                serialize_structure(inspect_cpu(cfg, env=env, runner=fake_runner))["virtualized"]["value"],
                True,
            )
            self.assertEqual(inspect_motherboard(cfg, env=env).board_name.status, AvailabilityStatus.VIRTUALIZED)
            self.assertEqual(inspect_bios(cfg, env=env).bios_version.status, AvailabilityStatus.VIRTUALIZED)
            self.assertEqual(inspect_memory(cfg, env=env, runner=fake_runner).memory_available_gib.value, 3.0)
            self.assertEqual(inspect_storage(cfg, env=env, runner=fake_runner).devices[0].media_type.value, "Virtual NVMe Disk")


if __name__ == "__main__":
    unittest.main()
