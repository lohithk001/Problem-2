"""Optional LLM provider integrations (Gemini and Ollama) with grounded validation."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from hardwaregpt.config import AppConfig
from hardwaregpt.schemas import AvailabilityStatus, MemoryInfo, GPUInfo, MotherboardInfo, BIOSInfo
from hardwaregpt.tool_registry import ToolExecutionResult

SYSTEM_INSTRUCTION = (
    "You are a Linux hardware assistant. Use only the supplied structured hardware data. "
    "Do not infer specifications that are not present. If information is unavailable, "
    "explicitly explain why. Distinguish detected hardware from virtualized hardware. "
    "Never invent values."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class LLMError(Exception):
    """Raised when an optional LLM provider call fails."""


class LLMProvider(Protocol):
    """Minimal provider protocol for optional Gemini and Ollama backends."""

    @property
    def label(self) -> str:
        """Human-readable provider/model label."""
        ...

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        """Generate a text or JSON completion."""
        ...


@dataclass(frozen=True)
class GeminiProvider:
    """Optional Google Gemini cloud provider (SDK first, stdlib REST fallback)."""

    api_key: str
    model: str = "gemini-2.5-flash"
    timeout_seconds: float = 20.0

    @property
    def label(self) -> str:
        return f"Gemini ({self.model})"

    def _complete_via_rest(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        generation_config: dict[str, Any] = {"temperature": 0.0}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"Gemini HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("Gemini returned invalid JSON.") from exc

        candidates = parsed.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict)
        ).strip()
        if not text:
            raise LLMError("Gemini returned an empty response.")
        return text

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return self._complete_via_rest(
                system_prompt,
                user_prompt,
                json_mode=json_mode,
            )

        try:
            client = genai.Client(api_key=self.api_key)
            config_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": 0.0,
            }
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            text = getattr(response, "text", None)
            if not text or not isinstance(text, str):
                raise LLMError("Gemini returned an empty response.")
            return text.strip()
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc


@dataclass(frozen=True)
class OllamaProvider:
    """Optional local Ollama provider over HTTP using Python's standard library."""

    base_url: str = "http://localhost:11434"
    model: str = "llama3.2"
    timeout_seconds: float = 15.0

    @property
    def label(self) -> str:
        return f"Ollama ({self.model})"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        endpoint = f"{self.base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("Ollama returned invalid JSON.") from exc

        message = parsed.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not content or not isinstance(content, str):
            raise LLMError("Ollama returned an empty message.")
        return content.strip()


def create_llm_provider(config: AppConfig) -> tuple[LLMProvider | None, str]:
    """Create configured optional LLM provider and return (provider, status_label)."""
    provider_name = config.llm_provider.strip().lower()
    if provider_name in ("", "none", "offline"):
        return None, "Offline mode"

    if provider_name == "gemini":
        if not config.gemini_api_key:
            return None, "Offline mode (GEMINI_API_KEY not set)"
        provider = GeminiProvider(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
        )
        return provider, provider.label

    if provider_name == "ollama":
        provider = OllamaProvider(
            base_url=config.ollama_base_url,
            model=config.ollama_model,
        )
        return provider, provider.label

    return None, f"Offline mode (unknown provider {provider_name!r})"


def _strip_json_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text.strip()).strip()


def select_tools_with_llm(
    provider: LLMProvider,
    question: str,
    tool_declarations: Sequence[dict[str, Any]],
    *,
    conversation_context: Sequence[dict[str, str]] = (),
) -> list[dict[str, Any]]:
    """Ask the LLM to choose approved tool calls as JSON objects."""
    selector_system = (
        "You select read-only Linux hardware inspection tools for a user's question. "
        "Choose ONLY from the provided tool names and schemas. Never invent tool names "
        "or shell commands. Return strict JSON of the form: "
        '{"tool_calls": [{"name": "<tool_name>", "arguments": {}}]}.'
    )
    prompt_payload = {
        "question": question,
        "conversation_context": list(conversation_context[-6:]),
        "available_tools": list(tool_declarations),
    }
    raw = provider.complete(
        selector_system,
        json.dumps(prompt_payload, indent=2),
        json_mode=True,
    )
    try:
        parsed = json.loads(_strip_json_fences(raw))
    except json.JSONDecodeError as exc:
        raise LLMError("Model returned malformed JSON for tool selection.") from exc

    if not isinstance(parsed, dict):
        raise LLMError("Model tool selection must be a JSON object.")

    calls = parsed.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise LLMError("Model 'tool_calls' field must be a list.")
    return [c for c in calls if isinstance(c, dict)]


def answer_with_llm(
    provider: LLMProvider,
    question: str,
    results: Sequence[ToolExecutionResult],
    tool_declarations: Sequence[dict[str, Any]],
    *,
    conversation_context: Sequence[dict[str, str]] = (),
    is_wsl2: bool = False,
) -> str:
    """Generate a grounded natural-language answer from validated tool outputs."""
    structured_results = [
        {
            "tool_name": res.tool_name,
            "ok": res.ok,
            "data": res.serialized_data,
            "error": res.error,
        }
        for res in results
    ]
    prompt_payload = {
        "question": question,
        "environment_is_wsl2": is_wsl2,
        "conversation_context": list(conversation_context[-6:]),
        "response_style": (
            "Be concise, clear, and conversational. Directly answer the user's question in the first sentence "
            "using only the values in structured_hardware_results. If a requested field is unavailable, "
            "permission_required, or virtualized, clearly state why without guessing."
        ),
        "available_tools": [
            {"name": d["name"], "description": d["description"]}
            for d in tool_declarations
        ],
        "structured_hardware_results": structured_results,
    }
    return provider.complete(
        SYSTEM_INSTRUCTION,
        json.dumps(prompt_payload, indent=2),
        json_mode=False,
    )


def validate_llm_answer(
    answer_text: str,
    results: Sequence[ToolExecutionResult],
) -> tuple[bool, str | None]:
    """Verify the LLM did not fabricate values for fields marked unavailable."""
    text = answer_text.strip()
    if not text:
        return False, "LLM produced an empty answer."

    lower = text.lower()
    for res in results:
        if not res.ok or res.data is None:
            continue
        data = res.data

        if isinstance(data, MemoryInfo):
            if data.memory_slots.status != AvailabilityStatus.AVAILABLE:
                if re.search(r"\b\d+\s+(?:ram|memory|dimm)\s+slots?\b", lower):
                    return (
                        False,
                        "LLM cited a RAM slot count although memory_slots is unavailable.",
                    )

        if isinstance(data, GPUInfo):
            if data.gpu_count.is_available and data.gpu_count.value == 0:
                if re.search(r"\b(rtx|gtx|radeon|geforce)\b", lower):
                    return (
                        False,
                        "LLM named a discrete GPU although gpu_count is 0.",
                    )

        if isinstance(data, MotherboardInfo):
            if (
                data.board_name.status != AvailabilityStatus.AVAILABLE
                and data.board_vendor.status != AvailabilityStatus.AVAILABLE
            ):
                if re.search(r"\b(?:motherboard|board)\s+(?:is|model\s+is)\s+[a-z0-9_-]{3,}", lower):
                    if not any(
                        marker in lower
                        for marker in ("unavailable", "cannot", "not available", "virtualized", "wsl2")
                    ):
                        return (
                            False,
                            "LLM claimed a motherboard model although DMI board fields are unavailable.",
                        )

        if isinstance(data, BIOSInfo):
            if data.bios_version.status != AvailabilityStatus.AVAILABLE:
                if re.search(r"\bbios\s+version\s+(?:is\s+)?[a-z0-9._-]{2,}", lower):
                    if not any(
                        marker in lower
                        for marker in ("unavailable", "cannot", "not available", "virtualized", "wsl2")
                    ):
                        return (
                            False,
                            "LLM claimed a BIOS version although bios_version is unavailable.",
                        )

    return True, None
