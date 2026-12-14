"""Unit tests for Phase 2 hardware collectors and restricted command execution."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hardwaregpt.collectors import (
    CommandResult,
    collect_cpu,
    collect_dmi,
    collect_gpu,
    collect_memory,
    collect_os,
    collect_storage,
    run_restricted_command,
)
from hardwaregpt.config import AppConfig, detect_environment


def _linux_env(
    root: Path,
    *,
    wsl2: bool = False,
) -> tuple[AppConfig, object]:
    proc_root = root / "proc"
    sys_root = root / "sys"
    etc_root = root / "etc"
    dev_root = root / "dev"
    proc_root.mkdir(exist_ok=True)
    sys_root.mkdir(exist_ok=True)
    etc_root.mkdir(exist_ok=True)
    dev_root.mkdir(exist_ok=True)

    release = "5.15.167.4-microsoft-standard-WSL2" if wsl2 else "6.8.0-45-generic"
    (proc_root / "version").write_text(
        f"Linux version {release} (gcc)",
        encoding="utf-8",
    )
    (etc_root / "os-release").write_text(
        'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n',
        encoding="utf-8",
    )
    cfg = AppConfig(
        proc_root=proc_root,
        sys_root=sys_root,
        etc_root=etc_root,
        dev_root=dev_root,
    )
    env = detect_environment(cfg, system_override="Linux", release_override=release)
    return cfg, env


class TestRestrictedRunner(unittest.TestCase):
    def test_rejects_unapproved_executable_and_paths(self) -> None:
        res_rm = run_restricted_command("rm", ("-rf", "/"))
        self.assertEqual(res_rm.status, "unsupported")

        res_path = run_restricted_command("/usr/bin/lscpu")
        self.assertEqual(res_path.status, "unsupported")

    def test_rejects_null_byte_argument(self) -> None:
        res = run_restricted_command("lscpu", ("-J\x00",))
        self.assertEqual(res.status, "error")

    def test_handles_missing_utility(self) -> None:
        res = run_restricted_command("lspci", ("-nn",), which_func=lambda _: None)
        self.assertEqual(res.status, "unsupported")

    def test_enforces_timeout_and_output_cap(self) -> None:
        cfg = AppConfig(command_timeout_seconds=1.0, max_output_bytes=10)
        with patch(
            "hardwaregpt.collectors.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["lscpu"], timeout=1.0),
        ):
            res_timeout = run_restricted_command(
                "lscpu", config=cfg, which_func=lambda _: "/usr/bin/lscpu"
            )
        self.assertEqual(res_timeout.status, "timeout")

        completed = subprocess.CompletedProcess(
            args=["/usr/bin/lscpu"],
            returncode=0,
            stdout=b"0123456789ABCDEF",
            stderr=b"",
        )
        with patch("hardwaregpt.collectors.subprocess.run", return_value=completed):
            res_cap = run_restricted_command(
                "lscpu", config=cfg, which_func=lambda _: "/usr/bin/lscpu"
            )
        self.assertEqual(res_cap.status, "ok")
        self.assertTrue(res_cap.truncated)
        self.assertEqual(res_cap.stdout, "0123456789")

    def test_detects_permission_denied_stderr(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["/usr/sbin/dmidecode"],
            returncode=1,
            stdout=b"",
            stderr=b"/dev/mem: Permission denied\n",
        )
        with patch("hardwaregpt.collectors.subprocess.run", return_value=completed):
            res = run_restricted_command(
                "dmidecode",
                ("-t", "memory"),
                which_func=lambda _: "/usr/sbin/dmidecode",
            )
        self.assertEqual(res.status, "permission_required")


class TestCPUAndMemoryCollectors(unittest.TestCase):
    def test_collect_cpu_from_proc_and_lscpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=False)
            (cfg.proc_root / "cpuinfo").write_text(
                "\n".join(
                    [
                        "processor\t: 0",
                        "vendor_id\t: GenuineIntel",
                        "model name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz",
                        "physical id\t: 0",
                        "core id\t\t: 0",
                        "cpu MHz\t\t: 2995.200",
                        "flags\t\t: fpu vme avx2",
                        "",
                        "processor\t: 1",
                        "vendor_id\t: GenuineIntel",
                        "model name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz",
                        "physical id\t: 0",
                        "core id\t\t: 0",
                        "cpu MHz\t\t: 2995.200",
                        "flags\t\t: fpu vme avx2",
                    ]
                ),
                encoding="utf-8",
            )
            lscpu_payload = {
                "lscpu": [
                    {"field": "Architecture:", "data": "x86_64"},
                    {"field": "CPU(s):", "data": "4"},
                    {"field": "Thread(s) per core:", "data": "2"},
                    {"field": "Core(s) per socket:", "data": "2"},
                    {"field": "Socket(s):", "data": "1"},
                    {"field": "Model name:", "data": "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz"},
                    {"field": "CPU max MHz:", "data": "4100.0000"},
                ]
            }

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "lscpu":
                    return CommandResult(exe, args, "ok", 0, json.dumps(lscpu_payload))
                return CommandResult(exe, args, "unsupported")

            data = collect_cpu(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertEqual(data.model_name, "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz")
            self.assertEqual(data.logical_processors, 4)
            self.assertEqual(data.physical_cores, 2)
            self.assertEqual(data.threads_per_core, 2)
            self.assertEqual(data.max_mhz, 4100.0)
            self.assertFalse(data.hypervisor_detected)
            self.assertEqual(data.sources, ("/proc/cpuinfo", "lscpu"))

    def test_collect_memory_proc_and_dmidecode_permission_denied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=False)
            (cfg.proc_root / "meminfo").write_text(
                "MemTotal:       16384000 kB\nMemFree:         4096000 kB\nMemAvailable:   10240000 kB\n",
                encoding="utf-8",
            )

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "dmidecode":
                    return CommandResult(
                        exe,
                        args,
                        "permission_required",
                        1,
                        error="/dev/mem: Permission denied",
                    )
                return CommandResult(exe, args, "unsupported")

            data = collect_memory(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertEqual(data.total_bytes, 16384000 * 1024)
            self.assertEqual(data.available_bytes, 10240000 * 1024)
            self.assertIsNone(data.total_slots)
            self.assertEqual(data.dmidecode_status, "permission_required")

    def test_collect_memory_dmidecode_slots_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=False)
            (cfg.proc_root / "meminfo").write_text("MemTotal: 16777216 kB\n", encoding="utf-8")
            dmi_out = """
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tMaximum Capacity: 64 GB

Handle 0x0011, DMI type 17, 40 bytes
Memory Device
\tSize: 16 GB
\tLocator: DIMM_A1
\tType: DDR4
\tSpeed: 3200 MT/s
\tManufacturer: Crucial

Handle 0x0012, DMI type 17, 40 bytes
Memory Device
\tSize: No Module Installed
\tLocator: DIMM_B1
\tType: Unknown
"""

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "dmidecode":
                    return CommandResult(exe, args, "ok", 0, dmi_out)
                return CommandResult(exe, args, "unsupported")

            data = collect_memory(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertEqual(data.total_slots, 2)
            self.assertEqual(data.occupied_slots, 1)
            self.assertEqual(data.max_capacity_bytes, 64 * 1024**3)
            self.assertEqual(data.dmidecode_status, "available")
            self.assertEqual(data.slots[0].manufacturer, "Crucial")
            self.assertFalse(data.slots[1].populated)


class TestGPUStorageDMIAndOS(unittest.TestCase):
    def test_collect_gpu_sysfs_and_lspci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=False)
            dev_dir = cfg.sys_root / "class" / "drm" / "card0" / "device"
            dev_dir.mkdir(parents=True)
            (dev_dir / "vendor").write_text("0x10de\n", encoding="utf-8")
            (dev_dir / "device").write_text("0x25a0\n", encoding="utf-8")
            (dev_dir / "uevent").write_text(
                "DRIVER=nvidia\nPCI_SLOT_NAME=0000:01:00.0\n",
                encoding="utf-8",
            )

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "lspci":
                    return CommandResult(
                        exe,
                        args,
                        "ok",
                        0,
                        "01:00.0 3D controller [0302]: NVIDIA Corporation GA107M [GeForce RTX 3050 Mobile] [10de:25a0] (rev a1)\n",
                    )
                return CommandResult(exe, args, "unsupported")

            data = collect_gpu(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertEqual(len(data.devices), 1)
            self.assertEqual(data.devices[0].vendor, "NVIDIA")
            self.assertIn("RTX 3050", data.devices[0].name or "")
            self.assertEqual(data.devices[0].driver, "nvidia")
            self.assertFalse(data.devices[0].is_virtual)

    def test_collect_gpu_wsl2_vgem_and_dxg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=True)
            dev_dir = cfg.sys_root / "class" / "drm" / "card0" / "device"
            dev_dir.mkdir(parents=True)
            (dev_dir / "uevent").write_text("MODALIAS=platform:vgem\n", encoding="utf-8")
            (cfg.dev_root / "dxg").write_text("", encoding="utf-8")

            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            data = collect_gpu(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertEqual(len(data.devices), 2)
            self.assertEqual(data.devices[0].name, "Virtual GEM DRM Device (vgem)")
            self.assertEqual(data.devices[0].driver, "vgem")
            self.assertTrue(data.devices[0].is_virtual)
            self.assertIn("/dev/dxg", data.devices[1].name or "")
            self.assertTrue(data.wsl_dxg_present)

    def test_collect_storage_nvme_and_sata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=False)
            nvme = cfg.sys_root / "block" / "nvme0n1"
            (nvme / "queue").mkdir(parents=True)
            (nvme / "device").mkdir(parents=True)
            (nvme / "size").write_text("1000215216\n", encoding="utf-8")
            (nvme / "queue" / "rotational").write_text("0\n", encoding="utf-8")
            (nvme / "device" / "model").write_text("Samsung SSD 980 500GB\n", encoding="utf-8")

            loop0 = cfg.sys_root / "block" / "loop0"
            loop0.mkdir(parents=True)
            (loop0 / "size").write_text("1024\n", encoding="utf-8")

            lsblk_json = {
                "blockdevices": [
                    {
                        "name": "nvme0n1",
                        "size": 512110190592,
                        "type": "disk",
                        "tran": "nvme",
                        "rota": False,
                        "model": "Samsung SSD 980 500GB",
                        "vendor": None,
                    },
                    {
                        "name": "sda",
                        "size": 1000204886016,
                        "type": "disk",
                        "tran": "sata",
                        "rota": True,
                        "model": "WDC WD10EZEX",
                        "vendor": "ATA",
                    },
                ]
            }

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "lsblk":
                    return CommandResult(exe, args, "ok", 0, json.dumps(lsblk_json))
                return CommandResult(exe, args, "unsupported")

            data = collect_storage(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            names = [d.name for d in data.devices]
            self.assertEqual(names, ["nvme0n1", "sda"])
            self.assertEqual(data.devices[0].transport, "nvme")
            self.assertFalse(data.devices[0].rotational)
            self.assertEqual(data.devices[1].transport, "sata")
            self.assertTrue(data.devices[1].rotational)

    def test_collect_dmi_wsl2_virtualized_vs_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env_wsl = _linux_env(Path(tmp), wsl2=True)
            dmi_wsl = collect_dmi(cfg, env=env_wsl)
            self.assertEqual(dmi_wsl.board_name.status, "virtualized")
            self.assertEqual(dmi_wsl.bios_version.status, "virtualized")
            self.assertIsNone(dmi_wsl.board_name.value)

        with tempfile.TemporaryDirectory() as tmp:
            cfg, env_native = _linux_env(Path(tmp), wsl2=False)
            dmi_dir = cfg.sys_root / "class" / "dmi" / "id"
            dmi_dir.mkdir(parents=True)
            (dmi_dir / "board_vendor").write_text("LENOVO\n", encoding="utf-8")
            (dmi_dir / "board_name").write_text("LNVNB161216\n", encoding="utf-8")
            (dmi_dir / "bios_version").write_text("GGCN50WW\n", encoding="utf-8")

            dmi_native = collect_dmi(cfg, env=env_native)
            self.assertEqual(dmi_native.board_vendor.status, "available")
            self.assertEqual(dmi_native.board_vendor.value, "LENOVO")
            self.assertEqual(dmi_native.board_name.value, "LNVNB161216")
            self.assertEqual(dmi_native.bios_version.value, "GGCN50WW")

    def test_collect_os_reads_os_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _linux_env(Path(tmp), wsl2=True)
            os_data = collect_os(cfg, env=env)
            self.assertEqual(os_data.os_name, "Ubuntu 24.04.1 LTS")
            self.assertEqual(os_data.os_id, "ubuntu")
            self.assertEqual(os_data.os_version, "24.04")
            self.assertTrue(os_data.is_wsl2)


if __name__ == "__main__":
    unittest.main()
