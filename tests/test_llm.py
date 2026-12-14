"""Unit tests for Phase 6 optional Gemini/Ollama integration and grounding checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from hardwaregpt.assistant import HardwareAssistant
from hardwaregpt.collectors import CommandResult
from hardwaregpt.config import AppConfig, detect_environment
from hardwaregpt.llm import (
    GeminiProvider,
    LLMError,
    OllamaProvider,
    create_llm_provider,
    select_tools_with_llm,
)


def _wsl_env(root: Path) -> tuple[AppConfig, object]:
    proc_root = root / "proc"
    sys_root = root / "sys"
    etc_root = root / "etc"
    dev_root = root / "dev"
    proc_root.mkdir()
    sys_root.mkdir()
    etc_root.mkdir()
    dev_root.mkdir()

    (proc_root / "version").write_text(
        "Linux version 5.15.167.4-microsoft-standard-WSL2", encoding="utf-8"
    )
    (etc_root / "os-release").write_text(
        'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\n', encoding="utf-8"
    )
    (proc_root / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: Intel Core i5\n", encoding="utf-8"
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       8388608 kB\nMemAvailable:   4194304 kB\n", encoding="utf-8"
    )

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
    return cfg, env


class _FakeLLM:
    def __init__(self, responses: list[str], label: str = "FakeLLM") -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str, bool]] = []
        self._label = label

    @property
    def label(self) -> str:
        return self._label

    def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> str:
        self.calls.append((system_prompt, user_prompt, json_mode))
        return self._responses.pop(0)


class TestLLMIntegration(unittest.TestCase):
    def test_provider_factory_defaults_offline_when_unconfigured(self) -> None:
        provider, label = create_llm_provider(AppConfig(llm_provider="none"))
        self.assertIsNone(provider)
        self.assertEqual(label, "Offline mode")

        provider_g, label_g = create_llm_provider(
            AppConfig(llm_provider="gemini", gemini_api_key=None)
        )
        self.assertIsNone(provider_g)
        self.assertIn("GEMINI_API_KEY", label_g)

        provider_o, label_o = create_llm_provider(
            AppConfig(llm_provider="ollama", ollama_model="llama3.2")
        )
        self.assertIsInstance(provider_o, OllamaProvider)
        self.assertEqual(label_o, "Ollama (llama3.2)")

    def test_ollama_provider_parses_http_json_response(self) -> None:
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {"message": {"content": "Your system reports 8.0 GiB of RAM."}}
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2")
        with patch("urllib.request.urlopen", return_value=fake_resp):
            out = provider.complete("sys", "user")
        self.assertEqual(out, "Your system reports 8.0 GiB of RAM.")

    def test_gemini_rest_fallback_parses_generate_content(self) -> None:
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "You have 8.0 GiB of RAM in WSL2."}]}}
                ]
            }
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        provider = GeminiProvider(api_key="demo-key", model="gemini-2.5-flash")
        with patch("urllib.request.urlopen", return_value=fake_resp):
            out = provider._complete_via_rest("sys", "user")
        self.assertEqual(out, "You have 8.0 GiB of RAM in WSL2.")

    def test_deterministic_question_skips_tool_selection_llm_and_polishes_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _wsl_env(Path(tmp))
            fake_llm = _FakeLLM(
                ["Your WSL2 Linux environment currently has 8.0 GiB of RAM (4.0 GiB available)."],
                label="Gemini (gemini-2.5-flash)",
            )
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=fake_runner,  # type: ignore[arg-type]
                llm_provider=fake_llm,
            )

            res = assistant.ask("How much RAM do I have?")
            # Exactly 1 LLM call (answer polishing only; tool routing stayed deterministic)
            self.assertEqual(len(fake_llm.calls), 1)
            self.assertFalse(fake_llm.calls[0][2])  # json_mode=False
            self.assertEqual(res.tools_executed, ("get_memory_info",))
            self.assertIn("8.0 GiB", res.answer)
            self.assertEqual(res.answer_mode, "LLM interpretation (Gemini (gemini-2.5-flash))")

    def test_deterministic_question_falls_back_cleanly_on_llm_error(self) -> None:
        class _FailingLLM:
            label = "Gemini (gemini-2.5-flash)"

            def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> str:
                raise LLMError("network down")

        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _wsl_env(Path(tmp))
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=fake_runner,  # type: ignore[arg-type]
                llm_provider=_FailingLLM(),
            )
            res = assistant.ask("How much RAM do I have?")
            self.assertIn("8.0 GiB", res.answer)
            self.assertEqual(res.answer_mode, "Direct system inspection + Derived calculation")

    def test_llm_tool_selection_validates_and_rejects_unapproved_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _wsl_env(Path(tmp))
            fake_llm = _FakeLLM(
                [
                    json.dumps(
                        {
                            "tool_calls": [
                                {"name": "run_bash", "arguments": {"cmd": "id"}},
                                {"name": "get_memory_info", "arguments": {}},
                            ]
                        }
                    ),
                    "This WSL2 environment has 8.0 GiB total memory (4.0 GiB available), which is tight for large local models.",
                ]
            )
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=fake_runner,  # type: ignore[arg-type]
                llm_provider=fake_llm,
            )

            res = assistant.ask("Is this machine suitable for running heavy workloads?")
            self.assertEqual(res.tools_executed, ("get_memory_info",))
            self.assertEqual(res.answer_mode, "LLM interpretation")
            self.assertIn("8.0 GiB", res.answer)

    def test_llm_hallucinated_slots_blocked_and_falls_back_to_grounded_formatter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, env = _wsl_env(Path(tmp))
            fake_llm = _FakeLLM(
                [
                    json.dumps({"tool_calls": [{"name": "get_memory_info", "arguments": {}}]}),
                    "Your laptop has 2 RAM slots occupied with 8 GiB total.",
                ]
            )
            fake_runner = lambda exe, args: CommandResult(exe, args, "unsupported")
            assistant = HardwareAssistant(
                cfg,
                env=env,  # type: ignore[arg-type]
                runner=fake_runner,  # type: ignore[arg-type]
                llm_provider=fake_llm,
            )

            res = assistant.ask("Tell me about my machine's upgrade potential")
            self.assertIn("failed evidence check", res.answer)
            self.assertIn("8.0 GiB", res.answer)
            self.assertNotEqual(res.answer_mode, "LLM interpretation")

    def test_select_tools_strips_markdown_fences(self) -> None:
        fake_llm = _FakeLLM(['```json\n{"tool_calls": [{"name": "get_cpu_info", "arguments": {}}]}\n```'])
        calls = select_tools_with_llm(fake_llm, "question", [])
        self.assertEqual(calls, [{"name": "get_cpu_info", "arguments": {}}])


if __name__ == "__main__":
    unittest.main()
