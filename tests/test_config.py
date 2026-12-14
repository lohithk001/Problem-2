"""Tests for Phase 1 environment inspection and configuration."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hardwaregpt.config import AppConfig, detect_environment, load_config


class TestConfigAndEnvironment(unittest.TestCase):
    def test_detect_wsl2_ubuntu_from_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root = root / "proc"
            sys_root = root / "sys"
            etc_root = root / "etc"
            proc_root.mkdir()
            (sys_root / "class" / "drm").mkdir(parents=True)
            (sys_root / "block").mkdir(parents=True)
            etc_root.mkdir()

            (proc_root / "version").write_text(
                "Linux version 5.15.167.4-microsoft-standard-WSL2 (gcc) #1 SMP",
                encoding="utf-8",
            )
            (proc_root / "cpuinfo").write_text("processor\t: 0\n", encoding="utf-8")
            (proc_root / "meminfo").write_text("MemTotal: 4000000 kB\n", encoding="utf-8")
            (etc_root / "os-release").write_text(
                'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04 LTS"\n',
                encoding="utf-8",
            )

            cfg = AppConfig(proc_root=proc_root, sys_root=sys_root, etc_root=etc_root)
            env = detect_environment(
                cfg,
                system_override="Linux",
                release_override="5.15.167.4-microsoft-standard-WSL2",
            )

            self.assertTrue(env.is_linux)
            self.assertTrue(env.is_wsl2)
            self.assertEqual(env.os_name, "Ubuntu 24.04 LTS")
            self.assertEqual(env.environment_label, "Ubuntu 24.04 LTS / WSL2")
            self.assertTrue(env.available_sources["/proc/cpuinfo"])
            self.assertTrue(env.available_sources["/proc/meminfo"])
            self.assertFalse(env.available_sources["/sys/class/dmi/id"])

    def test_detect_native_linux_from_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root = root / "proc"
            sys_root = root / "sys"
            etc_root = root / "etc"
            proc_root.mkdir()
            (sys_root / "class" / "dmi" / "id").mkdir(parents=True)
            etc_root.mkdir()

            (proc_root / "version").write_text(
                "Linux version 6.8.0-45-generic (Ubuntu)",
                encoding="utf-8",
            )
            (etc_root / "os-release").write_text(
                'PRETTY_NAME="Ubuntu 24.04.1 LTS"\n',
                encoding="utf-8",
            )

            cfg = AppConfig(proc_root=proc_root, sys_root=sys_root, etc_root=etc_root)
            env = detect_environment(
                cfg,
                system_override="Linux",
                release_override="6.8.0-45-generic",
            )

            self.assertTrue(env.is_linux)
            self.assertFalse(env.is_wsl2)
            self.assertEqual(env.environment_label, "Ubuntu 24.04.1 LTS")
            self.assertTrue(env.available_sources["/sys/class/dmi/id"])

    def test_detect_non_linux_marks_linux_sources_unavailable(self) -> None:
        env = detect_environment(
            AppConfig(),
            system_override="Windows",
            release_override="11",
        )
        self.assertFalse(env.is_linux)
        self.assertFalse(env.is_wsl2)
        self.assertFalse(any(env.available_sources.values()))
        self.assertTrue(all(v is None for v in env.available_utilities.values()))

    def test_load_config_defaults_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = Path(tmp) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_config(env_file=missing_env)
                self.assertEqual(cfg.llm_provider, "none")
                self.assertIsNone(cfg.gemini_api_key)
                self.assertEqual(cfg.command_timeout_seconds, 5.0)
                self.assertEqual(cfg.max_output_bytes, 262_144)

            dotenv = Path(tmp) / ".env"
            dotenv.write_text(
                'GEMINI_API_KEY="test-key-123"\nGEMINI_MODEL=gemini-2.5-flash\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg_dotenv = load_config(env_file=dotenv)
                self.assertEqual(cfg_dotenv.llm_provider, "gemini")
                self.assertEqual(cfg_dotenv.gemini_api_key, "test-key-123")
                self.assertEqual(cfg_dotenv.gemini_model, "gemini-2.5-flash")

            with patch.dict(
                os.environ,
                {
                    "HARDWAREGPT_LLM_PROVIDER": "ollama",
                    "OLLAMA_MODEL": "qwen2.5:7b",
                },
                clear=True,
            ):
                cfg_override = load_config(env_file=dotenv)
                self.assertEqual(cfg_override.llm_provider, "ollama")
                self.assertEqual(cfg_override.ollama_model, "qwen2.5:7b")


if __name__ == "__main__":
    unittest.main()
