"""Unit tests for Phase 4 safe tool registry and argument validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hardwaregpt.collectors import CommandResult
from hardwaregpt.config import AppConfig, detect_environment
from hardwaregpt.tool_registry import (
    ToolValidationError,
    UnknownToolError,
    create_default_registry,
)


def _fixture_env(root: Path) -> tuple[AppConfig, object]:
    proc_root = root / "proc"
    sys_root = root / "sys"
    etc_root = root / "etc"
    dev_root = root / "dev"
    proc_root.mkdir()
    sys_root.mkdir()
    etc_root.mkdir()
    dev_root.mkdir()

    (proc_root / "version").write_text("Linux version 6.8.0-45-generic", encoding="utf-8")
    (etc_root / "os-release").write_text(
        'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n',
        encoding="utf-8",
    )
    (proc_root / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen 5 5600X\nphysical id\t: 0\ncore id\t: 0\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       16777216 kB\nMemAvailable:   12582912 kB\n",
        encoding="utf-8",
    )
    dmi = sys_root / "class" / "dmi" / "id"
    dmi.mkdir(parents=True)
    (dmi / "board_vendor").write_text("ASUS\n", encoding="utf-8")
    (dmi / "board_name").write_text("ROG STRIX B550-F\n", encoding="utf-8")
    (dmi / "bios_version").write_text("3607\n", encoding="utf-8")

    cfg = AppConfig(
        proc_root=proc_root,
        sys_root=sys_root,
        etc_root=etc_root,
        dev_root=dev_root,
    )
    env = detect_environment(cfg, system_override="Linux", release_override="6.8.0-45-generic")
    return cfg, env


class TestToolRegistry(unittest.TestCase):
    def test_default_registry_contains_expected_tools(self) -> None:
        registry = create_default_registry()
        names = registry.list_names()
        self.assertEqual(
            names,
            (
                "get_cpu_info",
                "get_memory_info",
                "get_gpu_info",
                "get_storage_info",
                "get_motherboard_info",
                "get_bios_info",
                "get_os_info",
                "get_system_summary",
            ),
        )
        declarations = registry.list_declarations()
        self.assertEqual(len(declarations), 8)
        for decl in declarations:
            self.assertFalse(decl["parameters"]["additionalProperties"])

    def test_rejects_unknown_and_arbitrary_command_tools(self) -> None:
        registry = create_default_registry()
        for bad_name in ("bash", "sh", "rm -rf /", "cat /etc/passwd", "", "get_cpu_info; id"):
            with self.assertRaises(UnknownToolError):
                registry.execute(bad_name)

    def test_rejects_invalid_arguments_and_unexpected_keys(self) -> None:
        registry = create_default_registry()
        with self.assertRaises(ToolValidationError):
            registry.execute("get_cpu_info", {"cmd": "uname -a"})
        with self.assertRaises(ToolValidationError):
            registry.execute("get_cpu_info", "uname -a")
        with self.assertRaises(ToolValidationError):
            registry.execute("get_memory_info", {"include_slot_details": "yes"})
        with self.assertRaises(ToolValidationError):
            registry.execute("get_memory_info", {"include_slot_details": 1})

    def test_executes_all_registered_tools_on_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _fixture_env(Path(tmp))
            registry = create_default_registry()
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")

            cpu_res = registry.execute("get_cpu_info", config=cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
            self.assertTrue(cpu_res.ok)
            self.assertEqual(
                cpu_res.serialized_data["model_name"]["value"],  # type: ignore[index]
                "AMD Ryzen 5 5600X",
            )

            mem_res = registry.execute(
                "get_memory_info",
                {"include_slot_details": False},
                config=cfg,
                env=env,  # type: ignore[arg-type]
                runner=fake_runner,
            )
            self.assertTrue(mem_res.ok)
            self.assertEqual(mem_res.serialized_data["memory_total_gib"]["value"], 16.0)  # type: ignore[index]

            for tool_name in (
                "get_gpu_info",
                "get_storage_info",
                "get_motherboard_info",
                "get_bios_info",
                "get_os_info",
                "get_system_summary",
            ):
                res = registry.execute(tool_name, config=cfg, env=env, runner=fake_runner)  # type: ignore[arg-type]
                self.assertTrue(res.ok)
                self.assertIsInstance(res.serialized_data, dict)

    def test_execute_untrusted_call_handles_bad_payloads_safely(self) -> None:
        registry = create_default_registry()
        bad_string = registry.execute_untrusted_call("run rm -rf")
        self.assertFalse(bad_string.ok)
        self.assertIn("mapping", bad_string.error or "")

        unknown = registry.execute_untrusted_call({"name": "execute_shell", "arguments": {"cmd": "id"}})
        self.assertFalse(unknown.ok)
        self.assertIn("not an approved hardware tool", unknown.error or "")

        bad_args = registry.execute_untrusted_call({"name": "get_cpu_info", "arguments": {"shell": True}})
        self.assertFalse(bad_args.ok)
        self.assertIn("Unexpected argument", bad_args.error or "")


if __name__ == "__main__":
    unittest.main()
