"""Simple interactive and single-shot CLI for HardwareGPT."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence, TextIO

from hardwaregpt.assistant import AssistantResponse, HardwareAssistant
from hardwaregpt.config import load_config


def format_cli_response(response: AssistantResponse) -> str:
    """Format an AssistantResponse for terminal display."""
    lines = ["", "HardwareGPT:", response.answer, ""]
    if response.sources:
        lines.append(f"Source: {', '.join(response.sources)}")
    if response.tools_executed:
        lines.append(f"Tools: {', '.join(response.tools_executed)}")
    lines.append(f"Mode: {response.answer_mode}")
    return "\n".join(lines)


def render_banner(assistant: HardwareAssistant) -> str:
    """Build startup banner showing environment, inspection status, and LLM mode."""
    inspection_status = (
        "Available"
        if (assistant.env.is_linux or assistant.env.is_windows)
        else f"Unavailable ({assistant.env.system})"
    )
    return "\n".join(
        [
            "HardwareGPT — Hardware Assistant",
            "",
            f"Environment: {assistant.env.environment_label}",
            f"Inspection: {inspection_status}",
            f"LLM: {assistant.llm_status}",
        ]
    )


def run_interactive(
    assistant: HardwareAssistant,
    *,
    input_stream: TextIO = sys.stdin,
    output_stream: TextIO = sys.stdout,
) -> int:
    """Run the interactive Q&A loop until exit or EOF."""
    print(render_banner(assistant), file=output_stream)
    while True:
        print("\nYou: ", end="", flush=True, file=output_stream)
        line = input_stream.readline()
        if not line:
            print("", file=output_stream)
            break
        question = line.strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            break
        if question.lower() in {"reset", "clear"}:
            assistant.reset_context()
            print("\nHardwareGPT:\nConversation context cleared.", file=output_stream)
            continue
        response = assistant.ask(question)
        print(format_cli_response(response), file=output_stream)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting single-question (--ask) or interactive chat."""
    parser = argparse.ArgumentParser(
        prog="hardwaregpt",
        description="Safe, grounded Linux Hardware Q&A Assistant.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single hardware question and exit.",
    )
    parser.add_argument(
        "--provider",
        choices=("none", "gemini", "ollama"),
        default=None,
        help="Override HARDWAREGPT_LLM_PROVIDER for this session.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Start the local minimal chatbot web UI instead of terminal REPL.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host for --web (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for --web (default: 8000).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config()
    if args.provider is not None:
        from dataclasses import replace

        cfg = replace(cfg, llm_provider=args.provider)

    assistant = HardwareAssistant(cfg)
    if args.web:
        from hardwaregpt.web import serve_web

        return serve_web(assistant, host=args.host, port=args.port)

    if args.ask is not None:
        print(render_banner(assistant))
        response = assistant.ask(args.ask)
        print(format_cli_response(response))
        return 0

    return run_interactive(assistant)
