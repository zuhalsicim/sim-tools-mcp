# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The MCP server: the tools of tools.py on the SDK's low-level Server, served over stdio.

The low-level Server is used on purpose. It advertises exactly the input schemas written in
tools.py (units, limits, training box in every description) and leaves validation to us, so a bad
call comes back as a refusal the agent can read and act on (is_error true, with code, reason and
hint), never as a bare protocol error.

Run: python -m sim_tools_mcp
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import anyio
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
    ToolAnnotations,
)
from pydantic import BaseModel

from .tools import TOOLS, ToolBox, default_store_path

VERSION = "1.0.3"

INSTRUCTIONS = (
    "Tools over a verified 1D cooling simulation of a moulded polymer wall. Call describe_model first: it "
    "lists every input with unit, allowed range and training box. predict_cooling and sweep_parameter are "
    "fast and route to the solver by themselves when an input is outside the training box or the "
    "surrogate's answer fails a physics check; the answer's source field says who answered. Refusals "
    "come with a code, a reason and a hint. Every answer reports its cost."
)

ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ok", "tool", "cost"],
    "properties": {
        "ok": {"type": "boolean"},
        "tool": {"type": "string"},
        "result_id": {"type": ["string", "null"]},
        "answer": {"type": "object"},
        "refusal": {
            "type": "object",
            "required": ["code", "reason", "hint"],
            "properties": {
                "code": {"type": "string"},
                "reason": {"type": "string"},
                "hint": {"type": "string"},
                "details": {"type": "object"},
            },
        },
        "cost": {
            "type": "object",
            "required": ["wall_ms", "solver_runs", "surrogate_evals", "cache_hit"],
            "properties": {
                "wall_ms": {"type": "number"},
                "solver_runs": {"type": "integer"},
                "solver_ms": {"type": "number"},
                "surrogate_evals": {"type": "integer"},
                "surrogate_ms": {"type": "number"},
                "cache_hit": {"type": "boolean"},
            },
        },
    },
}


def _strip_titles(node: Any) -> Any:
    """Pydantic adds a 'title' to every property; it costs tokens and says nothing the name does not."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def input_schema(args: type[BaseModel]) -> dict[str, Any]:
    schema: dict[str, Any] = _strip_titles(args.model_json_schema())
    schema.pop("description", None)
    schema.setdefault("properties", {})
    return schema


def tool_definitions() -> list[Tool]:
    return [
        Tool(
            name=spec.name,
            title=spec.title,
            description=spec.description,
            input_schema=input_schema(spec.args),
            output_schema=ENVELOPE_SCHEMA,
            annotations=ToolAnnotations(
                title=spec.title,
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        for spec in TOOLS.values()
    ]


def to_result(envelope: dict[str, Any]) -> CallToolResult:
    text = json.dumps(envelope, separators=(",", ":"), allow_nan=False)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=envelope,
        is_error=not envelope["ok"],
    )


def build_server(toolbox: ToolBox) -> Server[Any]:
    tools = tool_definitions()

    async def list_tools(
        _ctx: ServerRequestContext[Any, Any], _params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        return ListToolsResult(tools=tools)

    async def call_tool(_ctx: ServerRequestContext[Any, Any], params: CallToolRequestParams) -> CallToolResult:
        # Computed on the event loop's own thread, one call at a time. In a worker thread the surrogate's
        # many short numpy and torch steps kept waiting for the GIL: a 41-point sweep took several times
        # longer there than in a plain script. A stdio server has one client, so nothing waits behind it.
        envelope = toolbox.call(params.name, params.arguments)
        return to_result(envelope)

    return Server(
        "sim-tools-mcp",
        version=VERSION,
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def _serve_stdio(server: Server[Any]) -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sim_tools_mcp", description="MCP server over cooling-surrogate (stdio).")
    parser.add_argument(
        "--int8-for-testing",
        action="store_true",
        help="serve cooling-surrogate's int8 copy of the model, which its gate blocked; only to test the guard",
    )
    args = parser.parse_args(argv)
    server = build_server(ToolBox.load(int8=args.int8_for_testing, store_path=default_store_path()))
    anyio.run(_serve_stdio, server)
