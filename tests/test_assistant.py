"""Unit tests for Phase 5 deterministic routing and grounded answers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hardwaregpt.assistant import HardwareAssistant, route_question
from hardwaregpt.collectors import CommandResult
from hardwaregpt.config import AppConfig, detect_environment


def _build_env(root: Path, *, wsl2: bool = False) -> tuple[AppConfig, object]:
    proc_root = root / "proc"
    sys_root = root / "sys"
    etc_root = root / "etc"
    dev_root = root / "dev"
    proc_root.mkdir()
    sys_root.mkdir()
    etc_root.mkdir()
    dev_root.mkdir()

    release = "5.15.167.4-microsoft-standard-WSL2" if wsl2 else "6.8.0-45-generic"
    (proc_root / "version").write_text(f"Linux version {release}", encoding="utf-8")
    (etc_root / "os-release").write_text(
        'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n',
        encoding="utf-8",
    )
    (proc_root / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: Intel(R) Core(TM) i7-12700H\nphysical id\t: 0\ncore id\t: 0\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       16777216 kB\nMemAvailable:   10485760 kB\n",
        encoding="utf-8",
    )

    nvme = sys_root / "block" / "nvme0n1"
    (nvme / "queue").mkdir(parents=True)
    (nvme / "device").mkdir(parents=True)
    (nvme / "size").write_text("1000215216\n", encoding="utf-8")
    (nvme / "queue" / "rotational").write_text("0\n", encoding="utf-8")
    (nvme / "device" / "model").write_text("WD Black SN850X\n", encoding="utf-8")

    drm = sys_root / "class" / "drm" / "card0" / "device"
    drm.mkdir(parents=True)
    (drm / "vendor").write_text("0x10de\n", encoding="utf-8")
    (drm / "device").write_text("0x25a0\n", encoding="utf-8")
    (drm / "uevent").write_text("DRIVER=nvidia\nPCI_SLOT_NAME=0000:01:00.0\n", encoding="utf-8")

    if not wsl2:
        dmi = sys_root / "class" / "dmi" / "id"
        dmi.mkdir(parents=True)
        (dmi / "board_vendor").write_text("LENOVO\n", encoding="utf-8")
        (dmi / "board_name").write_text("LNVNB161216\n", encoding="utf-8")
        (dmi / "bios_vendor").write_text("LENOVO\n", encoding="utf-8")
        (dmi / "bios_version").write_text("JNCN45WW\n", encoding="utf-8")

    cfg = AppConfig(
        proc_root=proc_root,
        sys_root=sys_root,
        etc_root=etc_root,
        dev_root=dev_root,
    )
    env = detect_environment(cfg, system_override="Linux", release_override=release)
    return cfg, env


class TestQuestionRouting(unittest.TestCase):
    def test_routes_core_hardware_questions_deterministically(self) -> None:
        cases = {
            "How much RAM do I have?": ("get_memory_info", "memory_total"),
            "How much memory is currently available?": ("get_memory_info", "memory_available"),
            "Can I upgrade my RAM?": ("get_memory_info", "memory_upgrade"),
            "How many RAM slots are occupied?": ("get_memory_info", "memory_slots"),
            "What CPU do I have?": ("get_cpu_info", "cpu_overview"),
            "How many CPU cores and threads are available?": ("get_cpu_info", "cpu_cores"),
            "What GPU is detected?": ("get_gpu_info", "gpu"),
            "How much video memory does my GPU have?": ("get_gpu_info", "gpu"),
            "Is my SSD NVMe or SATA?": ("get_storage_info", "storage_type"),
            "What storage devices are installed?": ("get_storage_info", "storage_overview"),
            "What motherboard model is detected?": ("get_motherboard_info", "motherboard"),
            "What BIOS version is installed?": ("get_bios_info", "bios"),
            "What Linux distro and kernel am I on?": ("get_os_info", "os"),
            "Give me a full system summary": ("get_system_summary", "summary"),
        }
        for question, (expected_tool, expected_intent) in cases.items():
            decision = route_question(question)
            self.assertTrue(decision.matched_deterministically, question)
            self.assertEqual(decision.tool_names, (expected_tool,), question)
            self.assertEqual(decision.intent, expected_intent, question)

    def test_word_boundary_avoids_false_positive_on_ram(self) -> None:
        decision = route_question("What parameters should I check for bottlenecks?")
        self.assertFalse(decision.matched_deterministically)
        self.assertEqual(decision.tool_names, ())

    def test_routes_multi_domain_question(self) -> None:
        decision = route_question("What CPU and RAM do I have?")
        self.assertTrue(decision.matched_deterministically)
        self.assertEqual(decision.tool_names, ("get_cpu_info", "get_memory_info"))
        self.assertEqual(decision.intent, "multi")


class TestAssistantOfflineAnswers(unittest.TestCase):
    def test_grounded_answers_native_linux_and_permission_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _build_env(Path(tmp), wsl2=False)

            def fake_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                if exe == "lscpu":
                    return CommandResult(
                        exe,
                        args,
                        "ok",
                        0,
                        json.dumps(
                            {
                                "lscpu": [
                                    {"field": "CPU(s):", "data": "20"},
                                    {"field": "Core(s) per socket:", "data": "14"},
                                    {"field": "Socket(s):", "data": "1"},
                                ]
                            }
                        ),
                    )
                if exe == "dmidecode":
                    return CommandResult(
                        exe,
                        args,
                        "permission_required",
                        1,
                        error="/dev/mem: Permission denied",
                    )
                return CommandResult(exe, args, "unsupported")

            assistant = HardwareAssistant(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]

            ram = assistant.ask("How much RAM do I have?")
            self.assertIn("16.0 GiB", ram.answer)
            self.assertIn("/proc/meminfo", ram.sources)
            self.assertEqual(ram.tools_executed, ("get_memory_info",))

            slots = assistant.ask("How many RAM slots are occupied?")
            self.assertIn("cannot determine", slots.answer.lower())
            self.assertIn("elevated permissions", slots.answer.lower())

            cores = assistant.ask("How many CPU cores and threads are available?")
            self.assertIn("14 physical cores", cores.answer)
            self.assertIn("20 logical processors", cores.answer)

            ssd = assistant.ask("Is my SSD NVMe or SATA?")
            self.assertIn("NVMe", ssd.answer)
            self.assertIn("/sys/block", ssd.sources)

            mobo = assistant.ask("What motherboard model is detected?")
            self.assertIn("LENOVO LNVNB161216", mobo.answer)

            bios = assistant.ask("What BIOS version is installed?")
            self.assertIn("JNCN45WW", bios.answer)

    def test_wsl2_honestly_reports_virtualized_dmi_and_ram_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _build_env(Path(tmp), wsl2=True)
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            assistant = HardwareAssistant(cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]

            mobo = assistant.ask("What motherboard model is detected?")
            self.assertIn("WSL2", mobo.answer)
            self.assertIn("cannot determine", mobo.answer.lower())

            upgrade = assistant.ask("Can I upgrade my RAM?")
            self.assertIn("WSL2", upgrade.answer)
            self.assertIn("cannot determine", upgrade.answer.lower())

            ram = assistant.ask("How much RAM do I have?")
            self.assertEqual(ram.sources, ("/proc/meminfo",))

            sto_up = assistant.ask("can i increase my storage")
            self.assertIn("cannot determine", sto_up.answer.lower())
            self.assertIn("WSL2", sto_up.answer)

            gpu_space = assistant.ask("is there a space for gpu")
            self.assertIn("cannot determine", gpu_space.answer.lower())
            self.assertIn("PCIe", gpu_space.answer)

    def test_followup_questions_reuse_topic_without_recollecting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _build_env(Path(tmp), wsl2=False)
            calls: list[str] = []

            def counting_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                calls.append(exe)
                if exe == "lscpu":
                    return CommandResult(
                        exe,
                        args,
                        "ok",
                        0,
                        json.dumps(
                            {
                                "lscpu": [
                                    {"field": "CPU(s):", "data": "16"},
                                    {"field": "Core(s) per socket:", "data": "8"},
                                    {"field": "Socket(s):", "data": "1"},
                                ]
                            }
                        ),
                    )
                return CommandResult(exe, args, "unsupported")

            assistant = HardwareAssistant(cfg, env=env, runner=counting_runner)  # type: ignore[arg-type]

            first = assistant.ask("What CPU do I have?")
            self.assertIn("i7-12700H", first.answer)
            self.assertEqual(calls.count("lscpu"), 1)

            followup = assistant.ask("How many cores does it have?")
            self.assertEqual(followup.tools_executed, ("get_cpu_info",))
            self.assertIn("8 physical cores", followup.answer)
            # Reused cached CPU inspection instead of re-running lscpu.
            self.assertEqual(calls.count("lscpu"), 1)

            ram = assistant.ask("How much RAM do I have?")
            self.assertEqual(ram.tools_executed, ("get_memory_info",))
            upgrade = assistant.ask("Can I upgrade it?")
            self.assertEqual(upgrade.tools_executed, ("get_memory_info",))

            gpu = assistant.ask("What about my GPU?")
            self.assertEqual(gpu.tools_executed, ("get_gpu_info",))
            self.assertIn("NVIDIA", gpu.answer)

    def test_ram_upgrade_headroom_answer_with_dmidecode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _build_env(Path(tmp), wsl2=False)
            dmi_out = """
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tMaximum Capacity: 64 GB

Handle 0x0011, DMI type 17, 40 bytes
Memory Device
\tSize: 16 GB
\tLocator: DIMM_A1
\tType: DDR4

Handle 0x0012, DMI type 17, 40 bytes
Memory Device
\tSize: No Module Installed
\tLocator: DIMM_B1
"""
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=lambda exe, args: CommandResult(exe, args, "ok", 0, dmi_out)
                if exe == "dmidecode"
                else CommandResult(exe, args, "unsupported"),
            )
            res = assistant.ask("Can I add more RAM, and how much?")
            self.assertIn("16.0 GiB", res.answer)
            self.assertIn("1 of 2 slots", res.answer)
            self.assertIn("64.0 GiB", res.answer)
            self.assertIn("48.0 GiB", res.answer)
            self.assertIn("32.0 GiB", res.answer)


if __name__ == "__main__":
    unittest.main()
