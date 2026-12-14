"""Explicit, validated tool registry for safe hardware inspection execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from hardwaregpt.collectors import CommandRunner
from hardwaregpt.config import AppConfig, EnvironmentInfo, detect_environment
from hardwaregpt.hardware import (
    inspect_bios,
    inspect_cpu,
    inspect_gpu,
    inspect_memory,
    inspect_motherboard,
    inspect_os,
    inspect_storage,
    inspect_system_summary,
)
from hardwaregpt.schemas import serialize_structure


class ToolRegistryError(Exception):
    """Base error for tool validation or dispatch failures."""


class UnknownToolError(ToolRegistryError):
    """Raised when a caller requests a tool not in the approved registry."""


class ToolValidationError(ToolRegistryError):
    """Raised when tool arguments fail schema validation."""


ToolHandler = Callable[
    [AppConfig, EnvironmentInfo, CommandRunner | None, dict[str, Any]], Any
]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for an approved hardware-inspection tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: ToolHandler

    def to_declaration(self) -> dict[str, Any]:
        """Return a JSON-serializable tool declaration for routers and LLMs."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome from executing an approved registry tool."""

    tool_name: str
    ok: bool
    data: Any = None
    serialized_data: dict[str, Any] | None = None
    error: str | None = None


def validate_tool_arguments(
    schema: Mapping[str, Any], raw_args: Any
) -> dict[str, Any]:
    """Strictly validate tool arguments against an explicit parameter schema."""
    if raw_args is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(raw_args, Mapping):
        args_dict = dict(raw_args)
    else:
        raise ToolValidationError(
            f"Tool arguments must be a JSON object/mapping, got {type(raw_args).__name__}."
        )

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional_allowed = schema.get("additionalProperties", False)

    for key in args_dict:
        if not isinstance(key, str):
            raise ToolValidationError("Tool argument keys must be strings.")
        if key not in properties and not additional_allowed:
            raise ToolValidationError(
                f"Unexpected argument {key!r} is not allowed by tool schema."
            )

    for req_key in required:
        if req_key not in args_dict:
            raise ToolValidationError(f"Missing required argument {req_key!r}.")

    validated: dict[str, Any] = {}
    for prop_name, prop_schema in properties.items():
        if prop_name not in args_dict:
            if "default" in prop_schema:
                validated[prop_name] = prop_schema["default"]
            continue

        val = args_dict[prop_name]
        expected_type = prop_schema.get("type")
        if expected_type == "boolean":
            if not isinstance(val, bool):
                raise ToolValidationError(
                    f"Argument {prop_name!r} must be a boolean, got {type(val).__name__}."
                )
        elif expected_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ToolValidationError(
                    f"Argument {prop_name!r} must be an integer, got {type(val).__name__}."
                )
        elif expected_type == "string":
            if not isinstance(val, str):
                raise ToolValidationError(
                    f"Argument {prop_name!r} must be a string, got {type(val).__name__}."
                )
            if "\x00" in val or len(val) > 256:
                raise ToolValidationError(
                    f"Argument {prop_name!r} failed string safety constraints."
                )
        validated[prop_name] = val

    return validated


class ToolRegistry:
    """Allowlisted registry owning all hardware tool definitions and execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid tool name: {spec.name!r}")
        if spec.name in self._tools:
            raise ValueError(f"Tool {spec.name!r} is already registered.")
        self._tools[spec.name] = spec

    def list_names(self) -> tuple[str, ...]:
        return tuple(self._tools.keys())

    def list_declarations(self) -> list[dict[str, Any]]:
        return [spec.to_declaration() for spec in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return isinstance(name, str) and name in self._tools

    def get(self, name: str) -> ToolSpec:
        if not isinstance(name, str) or name not in self._tools:
            raise UnknownToolError(f"Tool {name!r} is not an approved hardware tool.")
        return self._tools[name]

    def execute(
        self,
        name: str,
        arguments: Any = None,
        *,
        config: AppConfig | None = None,
        env: EnvironmentInfo | None = None,
        runner: CommandRunner | None = None,
    ) -> ToolExecutionResult:
        """Validate tool name and arguments, then invoke the trusted implementation."""
        spec = self.get(name)
        validated_args = validate_tool_arguments(spec.parameters_schema, arguments)
        cfg = config or AppConfig()
        environment = env or detect_environment(cfg)

        result_obj = spec.handler(cfg, environment, runner, validated_args)
        serialized = serialize_structure(result_obj)
        return ToolExecutionResult(
            tool_name=spec.name,
            ok=True,
            data=result_obj,
            serialized_data=serialized,
        )

    def execute_untrusted_call(
        self,
        payload: Any,
        *,
        config: AppConfig | None = None,
        env: EnvironmentInfo | None = None,
        runner: CommandRunner | None = None,
    ) -> ToolExecutionResult:
        """Safely execute a model/external tool-call dict without raising on bad input."""
        if not isinstance(payload, Mapping):
            return ToolExecutionResult(
                tool_name="<invalid>",
                ok=False,
                error="Tool call payload must be a mapping with 'name' and optional 'arguments'.",
            )
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolExecutionResult(
                tool_name="<invalid>",
                ok=False,
                error="Tool call must specify a non-empty string 'name'.",
            )
        arguments = payload.get("arguments")
        try:
            return self.execute(
                name,
                arguments,
                config=config,
                env=env,
                runner=runner,
            )
        except ToolRegistryError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error=str(exc),
            )


def _empty_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }


def create_default_registry() -> ToolRegistry:
    """Build the default registry of approved read-only hardware inspection tools."""
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="get_cpu_info",
            description=(
                "Inspect CPU model, vendor, architecture, physical cores, "
                "logical processors/threads, frequency, and virtualization status."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, runner, _args: inspect_cpu(cfg, env=env, runner=runner),
        )
    )

    registry.register(
        ToolSpec(
            name="get_memory_info",
            description=(
                "Inspect installed RAM, currently available and free memory, swap, "
                "SMBIOS physical memory slots, max capacity, and RAM upgradeability."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "include_slot_details": {
                        "type": "boolean",
                        "description": "Whether to include per-DIMM slot details when available.",
                        "default": True,
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=lambda cfg, env, runner, args: _handle_memory(cfg, env, runner, args),
        )
    )

    registry.register(
        ToolSpec(
            name="get_gpu_info",
            description=(
                "Inspect detected graphics/GPU devices, vendor, driver, VRAM, "
                "and WSL2 /dev/dxg paravirtualization status."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, runner, _args: inspect_gpu(cfg, env=env, runner=runner),
        )
    )

    registry.register(
        ToolSpec(
            name="get_storage_info",
            description=(
                "Inspect installed block storage devices, capacity, transport bus "
                "(NVMe, SATA, USB, VirtIO), rotational status, and SSD/HDD classification."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, runner, _args: inspect_storage(cfg, env=env, runner=runner),
        )
    )

    registry.register(
        ToolSpec(
            name="get_motherboard_info",
            description=(
                "Inspect motherboard vendor, board name, board version, and system "
                "product metadata from /sys/class/dmi/id."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, _runner, _args: inspect_motherboard(cfg, env=env),
        )
    )

    registry.register(
        ToolSpec(
            name="get_bios_info",
            description=(
                "Inspect BIOS/UEFI vendor, version, and release date from /sys/class/dmi/id."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, _runner, _args: inspect_bios(cfg, env=env),
        )
    )

    registry.register(
        ToolSpec(
            name="get_os_info",
            description=(
                "Inspect Linux distribution name, version, kernel release, architecture, "
                "hostname, and WSL2 status."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, _runner, _args: inspect_os(cfg, env=env),
        )
    )

    registry.register(
        ToolSpec(
            name="get_system_summary",
            description=(
                "Inspect a complete summary of OS, CPU, RAM, GPU, storage, "
                "motherboard, and BIOS hardware details."
            ),
            parameters_schema=_empty_schema(),
            handler=lambda cfg, env, runner, _args: inspect_system_summary(
                cfg, env=env, runner=runner
            ),
        )
    )

    return registry


def _handle_memory(
    cfg: AppConfig,
    env: EnvironmentInfo,
    runner: CommandRunner | None,
    args: dict[str, Any],
) -> Any:
    mem = inspect_memory(cfg, env=env, runner=runner)
    if args.get("include_slot_details", True):
        return mem
    # Omit detailed per-DIMM array if caller explicitly requested summary-only memory info.
    return type(mem)(
        memory_total_bytes=mem.memory_total_bytes,
        memory_total_gib=mem.memory_total_gib,
        memory_available_bytes=mem.memory_available_bytes,
        memory_available_gib=mem.memory_available_gib,
        memory_free_bytes=mem.memory_free_bytes,
        swap_total_bytes=mem.swap_total_bytes,
        swap_free_bytes=mem.swap_free_bytes,
        memory_slots=mem.memory_slots,
        memory_slots_occupied=mem.memory_slots_occupied,
        memory_max_capacity_bytes=mem.memory_max_capacity_bytes,
        memory_max_capacity_gib=mem.memory_max_capacity_gib,
        ram_upgradeable=mem.ram_upgradeable,
        slots=(),
        notes=mem.notes,
    )
