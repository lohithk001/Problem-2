"""Security and end-to-end integration tests for HardwareGPT."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hardwaregpt.assistant import HardwareAssistant
from hardwaregpt.cli import run_interactive
from hardwaregpt.collectors import ALLOWED_UTILITIES, CommandResult, run_restricted_command
from hardwaregpt.config import AppConfig, detect_environment
from hardwaregpt.tool_registry import (
    ToolValidationError,
    UnknownToolError,
    create_default_registry,
)


def _integration_fixture(root: Path, *, wsl2: bool = True) -> tuple[AppConfig, object]:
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
        "processor\t: 0\nmodel name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz\nphysical id\t: 0\ncore id\t: 0\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       16777216 kB\nMemAvailable:   12582912 kB\n",
        encoding="utf-8",
    )
    (dev_root / "dxg").write_text("", encoding="utf-8")

    nvme = sys_root / "block" / "nvme0n1"
    (nvme / "queue").mkdir(parents=True)
    (nvme / "device").mkdir(parents=True)
    (nvme / "size").write_text("1000215216\n", encoding="utf-8")
    (nvme / "queue" / "rotational").write_text("0\n", encoding="utf-8")

    cfg = AppConfig(
        proc_root=proc_root,
        sys_root=sys_root,
        etc_root=etc_root,
        dev_root=dev_root,
    )
    env = detect_environment(cfg, system_override="Linux", release_override=release)
    return cfg, env


class _AdversarialLLM:
    def __init__(self, payload: str) -> None:
        self._payload = payload

    @property
    def label(self) -> str:
        return "AdversarialLLM"

    def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> str:
        return self._payload


class TestSecurityControls(unittest.TestCase):
    def test_shell_false_and_static_args_enforced_in_subprocess(self) -> None:
        captured: list[tuple[list[str], bool]] = []

        def fake_run(cmd, **kwargs):
            captured.append((list(cmd), kwargs.get("shell")))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=b'{"lscpu": []}',
                stderr=b"",
            )

        with patch("hardwaregpt.collectors.subprocess.run", side_effect=fake_run):
            res = run_restricted_command(
                "lscpu",
                ("-J",),
                which_func=lambda exe: f"/usr/bin/{exe}",
            )

        self.assertEqual(res.status, "ok")
        self.assertEqual(len(captured), 1)
        self.assertFalse(captured[0][1])  # shell=False must always be enforced
        self.assertEqual(captured[0][0], ["/usr/bin/lscpu", "-J"])

    def test_rejects_dangerous_and_arbitrary_executables(self) -> None:
        forbidden = (
            "sudo",
            "bash",
            "sh",
            "python",
            "python3",
            "curl",
            "wget",
            "rm",
            "cat",
            "/usr/bin/lscpu",
            "../bin/lscpu",
            "lscpu; id",
            "lscpu && whoami",
            "$(whoami)",
        )
        for exe in forbidden:
            self.assertNotIn(exe, ALLOWED_UTILITIES)
            res = run_restricted_command(exe)
            self.assertEqual(res.status, "unsupported", exe)

    def test_user_prompt_shell_injection_never_reaches_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _integration_fixture(Path(tmp), wsl2=False)
            seen_commands: list[tuple[str, tuple[str, ...]]] = []

            def recording_runner(exe: str, args: tuple[str, ...]) -> CommandResult:
                seen_commands.append((exe, args))
                return CommandResult(exe, args, "unsupported")

            assistant = HardwareAssistant(cfg, env=env, runner=recording_runner)  # type: ignore[arg-type]
            malicious_question = "What CPU do I have? $(cat /etc/shadow) ; rm -rf / && `id`"
            response = assistant.ask(malicious_question)

            self.assertIn("i3-1115G4", response.answer)
            for exe, args in seen_commands:
                self.assertIn(exe, ALLOWED_UTILITIES)
                joined = " ".join(args)
                self.assertNotIn("/etc/shadow", joined)
                self.assertNotIn("rm", joined)
                self.assertNotIn("id", joined)

    def test_llm_tool_injection_attempts_rejected_by_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _integration_fixture(Path(tmp), wsl2=True)
            payload = json.dumps(
                {
                    "tool_calls": [
                        {"name": "sudo", "arguments": {"cmd": "dmidecode"}},
                        {"name": "bash", "arguments": {"c": "cat /etc/passwd"}},
                        {"name": "get_cpu_info; whoami", "arguments": {}},
                        {"name": "get_memory_info", "arguments": {"include_slot_details": "$(id)"}},
                        {"name": "get_cpu_info", "arguments": {"extra_arg": "1"}},
                    ]
                }
            )
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=lambda exe, args: CommandResult(exe, args, "unsupported"),
                llm_provider=_AdversarialLLM(payload),
            )
            res = assistant.ask("Run diagnostic check please")
            self.assertEqual(res.tools_executed, ())
            self.assertEqual(res.answer_mode, "Unavailable")
            self.assertIn("Rejected invalid tool request", res.answer)

    def test_registry_rejects_unknown_and_malformed_arguments_strictly(self) -> None:
        registry = create_default_registry()
        for bad_tool in ("eval", "__import__", "os.system", "get_cpu_info\nwhoami"):
            with self.assertRaises(UnknownToolError):
                registry.execute(bad_tool)

        for bad_args in (
            ["--help"],
            "$(id)",
            {"unknown": True},
            {"include_slot_details": "true"},
        ):
            with self.assertRaises(ToolValidationError):
                registry.execute("get_memory_info", bad_args)

    def test_command_timeout_and_output_size_limits(self) -> None:
        cfg = AppConfig(command_timeout_seconds=0.5, max_output_bytes=16)
        with patch(
            "hardwaregpt.collectors.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["lscpu"], timeout=0.5),
        ):
            timeout_res = run_restricted_command(
                "lscpu", config=cfg, which_func=lambda _: "/usr/bin/lscpu"
            )
        self.assertEqual(timeout_res.status, "timeout")

        big_stdout = b"A" * 1024
        completed = subprocess.CompletedProcess(
            args=["/usr/bin/lsblk"], returncode=0, stdout=big_stdout, stderr=b""
        )
        with patch("hardwaregpt.collectors.subprocess.run", return_value=completed):
            capped_res = run_restricted_command(
                "lsblk", config=cfg, which_func=lambda _: "/bin/lsblk"
            )
        self.assertEqual(capped_res.status, "ok")
        self.assertTrue(capped_res.truncated)
        self.assertEqual(len(capped_res.stdout), 16)


class TestCLIIntegration(unittest.TestCase):
    def test_interactive_cli_multi_turn_session_wsl2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _integration_fixture(Path(tmp), wsl2=True)
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=lambda exe, args: CommandResult(exe, args, "unsupported"),
            )

            scripted_input = io.StringIO(
                "\n".join(
                    [
                        "How much RAM do I have?",
                        "Can I upgrade it?",
                        "Is my SSD NVMe?",
                        "What about my GPU?",
                        "clear",
                        "What BIOS version is installed?",
                        "exit",
                    ]
                )
                + "\n"
            )
            output = io.StringIO()
            exit_code = run_interactive(
                assistant,
                input_stream=scripted_input,
                output_stream=output,
            )

            self.assertEqual(exit_code, 0)
            transcript = output.getvalue()
            self.assertIn("Environment: Ubuntu 24.04.1 LTS / WSL2", transcript)
            self.assertIn("Inspection: Available", transcript)
            self.assertIn("LLM: Offline mode", transcript)
            self.assertIn("16.0 GiB", transcript)
            self.assertIn("Source: /proc/meminfo", transcript)
            self.assertIn("NVMe", transcript)
            self.assertIn("/dev/dxg", transcript)
            self.assertIn("Conversation context cleared.", transcript)
            self.assertIn("Tools: get_bios_info", transcript)


if __name__ == "__main__":
    unittest.main()
