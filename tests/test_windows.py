"""Unit tests for native Windows hardware collectors (cross-platform via mocks)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from hardwaregpt.windows_collectors import (
    _parse_pnp_disk,
    collect_windows_cpu,
    collect_windows_gpu,
    collect_windows_memory,
    collect_windows_storage,
)


class TestWindowsCollectors(unittest.TestCase):
    def test_parse_pnp_disk_nvme_and_sata(self) -> None:
        nvme = _parse_pnp_disk(r"SCSI\Disk&Ven_NVMe&Prod_KINGSTON_SNV3S50\4&3b702f65&0&030000", 1)
        self.assertEqual(nvme.name, "PhysicalDrive1")
        self.assertEqual(nvme.transport, "nvme")
        self.assertEqual(nvme.model, "KINGSTON SNV3S50")
        self.assertFalse(nvme.rotational)

        sata = _parse_pnp_disk(r"SCSI\Disk&Ven_ATA&Prod_WDC_WD10SPZX-60Z\4&3b702f65&0&020000", 0)
        self.assertEqual(sata.transport, "sata")
        self.assertEqual(sata.model, "WDC WD10SPZX-60Z")

    def test_collect_windows_cpu_and_memory_with_cim(self) -> None:
        cpu = collect_windows_cpu(
            cim_query=lambda key: {
                "Name": "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz",
                "Manufacturer": "GenuineIntel",
                "NumberOfCores": 2,
                "NumberOfLogicalProcessors": 4,
                "MaxClockSpeed": 2995,
            }
            if key == "cpu"
            else None
        )
        self.assertEqual(cpu.model_name, "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz")
        self.assertEqual(cpu.physical_cores, 2)
        self.assertEqual(cpu.logical_processors, 4)
        self.assertIn("CIM:Win32_Processor", cpu.sources)

        with patch(
            "hardwaregpt.windows_collectors._get_windows_memory_status",
            return_value=(8 * 1024**3, 4 * 1024**3),
        ):
            mem = collect_windows_memory(
                cim_query=lambda key: {
                    "array": [{"MemoryDevices": 2, "MaxCapacity": 33554432}],
                    "dimms": [
                        {
                            "DeviceLocator": "DIMM 1",
                            "Capacity": 8 * 1024**3,
                            "Speed": 3200,
                            "Manufacturer": "Samsung",
                        }
                    ],
                }
                if key == "memory"
                else None
            )
        self.assertEqual(mem.total_bytes, 8 * 1024**3)
        self.assertEqual(mem.total_slots, 2)
        self.assertEqual(mem.occupied_slots, 1)
        self.assertEqual(mem.max_capacity_bytes, 33554432 * 1024)
        self.assertEqual(mem.dmidecode_status, "available")

    def test_collect_windows_gpu_and_storage_cim_fallback(self) -> None:
        gpu = collect_windows_gpu(
            cim_query=lambda key: [
                {
                    "Name": "Intel(R) UHD Graphics",
                    "AdapterCompatibility": "Intel Corporation",
                    "AdapterRAM": 1073741824,
                    "DriverVersion": "31.0.101.4502",
                }
            ]
            if key == "gpu"
            else None
        )
        self.assertEqual(len(gpu.devices), 1)
        self.assertEqual(gpu.devices[0].name, "Intel(R) UHD Graphics")
        self.assertEqual(gpu.devices[0].driver_version, "31.0.101.4502")

        sto = collect_windows_storage(
            cim_query=lambda key: [
                {
                    "DeviceId": "1",
                    "FriendlyName": "KINGSTON SNV3S500G",
                    "MediaType": "SSD",
                    "BusType": "NVMe",
                    "Size": 500107862016,
                }
            ]
            if key == "storage"
            else None
        )
        self.assertEqual(len(sto.devices), 1)
        self.assertEqual(sto.devices[0].transport, "nvme")
        self.assertFalse(sto.devices[0].rotational)
        self.assertEqual(sto.devices[0].name, "PhysicalDrive1")


if __name__ == "__main__":
    unittest.main()
