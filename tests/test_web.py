"""Integration tests for the minimal local web chatbot server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from hardwaregpt.assistant import HardwareAssistant
from hardwaregpt.collectors import CommandResult
from hardwaregpt.config import AppConfig, detect_environment
from hardwaregpt.web import create_web_server


def _fixture_assistant(root: Path) -> HardwareAssistant:
    proc_root = root / "proc"
    sys_root = root / "sys"
    etc_root = root / "etc"
    dev_root = root / "dev"
    proc_root.mkdir()
    (sys_root / "block" / "nvme0n1" / "queue").mkdir(parents=True)
    (sys_root / "block" / "nvme0n1" / "device").mkdir(parents=True)
    etc_root.mkdir()
    dev_root.mkdir()

    (proc_root / "version").write_text("Linux version 5.15.167.4-microsoft-standard-WSL2", encoding="utf-8")
    (etc_root / "os-release").write_text('PRETTY_NAME="Ubuntu 24.04.5 LTS"\n', encoding="utf-8")
    (proc_root / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text("MemTotal: 4194304 kB\nMemAvailable: 3145728 kB\n", encoding="utf-8")
    (sys_root / "block" / "nvme0n1" / "size").write_text("1000215216\n", encoding="utf-8")
    (sys_root / "block" / "nvme0n1" / "queue" / "rotational").write_text("0\n", encoding="utf-8")
    (dev_root / "dxg").write_text("", encoding="utf-8")

    cfg = AppConfig(proc_root=proc_root, sys_root=sys_root, etc_root=etc_root, dev_root=dev_root)
    env = detect_environment(cfg, system_override="Linux", release_override="5.15.167.4-microsoft-standard-WSL2")
    return HardwareAssistant(
        cfg,
        env=env,  # type: ignore[arg-type]
        runner=lambda exe, args: CommandResult(exe, args, "unsupported"),
    )


class TestWebServer(unittest.TestCase):
    def test_web_status_chat_followup_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assistant = _fixture_assistant(Path(tmp))
            server = create_web_server(assistant, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("HardwareGPT", html)
                self.assertIn('name="color-scheme"', html)

                with urllib.request.urlopen(f"{base}/api/status") as resp:
                    status = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(status["environment"], "Ubuntu 24.04.5 LTS / WSL2")
                self.assertEqual(status["llm"], "Offline mode")

                req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": "How much RAM do I have?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    chat1 = json.loads(resp.read().decode("utf-8"))
                self.assertIn("4.0 GiB", chat1["answer"])
                self.assertEqual(chat1["tools_executed"], ["get_memory_info"])
                self.assertEqual(chat1["sources"], ["/proc/meminfo"])

                # Follow-up question uses active memory context
                req2 = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": "Can I upgrade it?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2) as resp:
                    chat2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(chat2["tools_executed"], ["get_memory_info"])
                self.assertIn("WSL2", chat2["answer"])

                # Reset endpoint clears context
                reset_req = urllib.request.Request(f"{base}/api/reset", data=b"{}", method="POST")
                with urllib.request.urlopen(reset_req) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["ok"], True)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
