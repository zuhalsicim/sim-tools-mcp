# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Latency: each tool over a real stdio connection, against the same work done by direct calls.

Three layers per scenario, on the same inputs:
  library   cooling_surrogate called directly (the computation the tool has to do);
  tool      ToolBox.call in-process: validation, guards, result store, envelope;
  mcp       the call from an MCP client to the server subprocess over stdio, timed by the client.
Inputs differ from call to call, so nothing is served from the result store except where the
scenario says so. One CPU thread for torch everywhere.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from cooling_surrogate import checks, data, metrics, model, physics
from sim_tools_mcp.tools import BUNDLE_DIR, ToolBox

from .cases import BASE, random_in_box
from .clients import call, connect

SLOW_WARMUP = 2


def _stats(ms: list[float]) -> dict[str, Any]:
    return {
        "n": len(ms),
        "median_ms": round(statistics.median(ms), 4),
        "p95_ms": round(float(np.percentile(ms, 95)), 4),
    }


def _timed(fn: Callable[..., Any], *args: Any) -> float:
    start = time.perf_counter()
    fn(*args)
    return 1000.0 * (time.perf_counter() - start)


def _p(args: dict[str, Any]) -> np.ndarray[Any, Any]:
    return np.array([[float(args[n]) for n in physics.PARAM_NAMES]])


def scenarios(fast: int, slow: int, seed: int) -> list[dict[str, Any]]:
    net, meta = model.load(BUNDLE_DIR / "model")

    def surrogate_guarded(args: dict[str, Any]) -> None:
        p = _p(args)
        checks.run_all(model.predict(net, meta, p), p)

    def out_of_box(args: dict[str, Any]) -> None:
        p = _p(args)
        checks.run_all(model.predict(net, meta, p), p)
        physics.solve(p)

    def solver(args: dict[str, Any]) -> None:
        physics.solve(_p(args))

    def sweep(args: dict[str, Any]) -> None:
        values = np.linspace(float(args["start"]), float(args["stop"]), int(args["points"]))
        p = np.repeat(_p({**args, "mould_temp_c": 0.0}), int(args["points"]), axis=0)
        p[:, 1] = values
        checks.run_all(model.predict(net, meta, p), p)

    def compare(args: dict[str, Any]) -> None:
        p = _p(args)
        pred = model.predict(net, meta, p)
        checks.run_all(pred, p)
        sol = physics.solve(p)
        metrics.errors(pred, data.Split(inputs=p, t_cool=sol.t_cool, field=sol.field, heat=sol.heat))

    inbox = random_in_box(fast + 5, seed)
    inbox_slow = random_in_box(slow + SLOW_WARMUP, seed + 1)
    outside = [{**a, "thickness_mm": 3.5 + 0.01 * i} for i, a in enumerate(random_in_box(slow + SLOW_WARMUP, seed + 2))]
    fixed = {n: v for n, v in BASE.items() if n != "mould_temp_c"}
    sweeps = [
        {**fixed, "parameter": "mould_temp_c", "start": 20.0 + 0.01 * i, "stop": 60.0, "points": 41}
        for i in range(fast + 5)
    ]
    return [
        {"name": "describe_model", "tool": "describe_model", "inputs": [{}] * (fast + 5), "library": None},
        {
            "name": "predict_cooling, inside the box",
            "tool": "predict_cooling",
            "inputs": inbox,
            "library": surrogate_guarded,
        },
        {
            "name": "predict_cooling, same call again (result store)",
            "tool": "predict_cooling",
            "inputs": [inbox[0]] * (fast + 5),
            "library": None,
            "warm_with_first": True,
        },
        {
            "name": "sweep_parameter, 41 points inside the box",
            "tool": "sweep_parameter",
            "inputs": sweeps,
            "library": sweep,
        },
        {
            "name": "check_physics on a stored answer",
            "tool": "check_physics",
            "inputs": inbox,
            "library": None,
            "check": True,
        },
        {
            "name": "predict_cooling, outside the box (solver)",
            "tool": "predict_cooling",
            "inputs": outside,
            "library": out_of_box,
            "warmup": SLOW_WARMUP,
        },
        {"name": "run_solver", "tool": "run_solver", "inputs": inbox_slow, "library": solver, "warmup": SLOW_WARMUP},
        {
            "name": "compare_with_solver",
            "tool": "compare_with_solver",
            "inputs": inbox_slow,
            "library": compare,
            "warmup": SLOW_WARMUP,
        },
    ]


async def run(fast: int = 200, slow: int = 15, seed: int = 11, warmup: int = 5) -> dict[str, Any]:
    torch.set_num_threads(1)
    toolbox = ToolBox.load()
    rows: list[dict[str, Any]] = []
    async with connect("stdio") as client:
        for sc in scenarios(fast, slow, seed):
            inputs = sc["inputs"]
            w = sc.get("warmup", warmup)
            warm, timed = inputs[:w], inputs[w:]
            row: dict[str, Any] = {"scenario": sc["name"], "tool": sc["tool"]}
            if sc.get("check"):
                # check_physics needs stored answers: make them first in both layers, then check them.
                ids_tool = [toolbox.call("predict_cooling", a)["result_id"] for a in inputs]
                ids_mcp = [(await call(client, "predict_cooling", a)).envelope["result_id"] for a in inputs]
                tool_args = [{"result_id": i} for i in ids_tool]
                mcp_args = [{"result_id": i} for i in ids_mcp]
                net, meta = toolbox.net, toolbox.meta
                lib = []
                for a in timed:
                    p = _p(a)
                    pred = model.predict(net, meta, p)
                    lib.append(_timed(checks.run_all, pred, p))
                row["library"] = _stats(lib)
            else:
                tool_args = mcp_args = inputs
                if sc["library"] is not None:
                    for a in warm:
                        sc["library"](a)
                    row["library"] = _stats([_timed(sc["library"], a) for a in timed])
            if sc.get("warm_with_first"):
                toolbox.call(sc["tool"], inputs[0])
                await call(client, sc["tool"], inputs[0])
            for a in tool_args[:w]:
                toolbox.call(sc["tool"], a)
            row["tool"] = _stats([_timed(toolbox.call, sc["tool"], a) for a in tool_args[w:]])
            for a in mcp_args[:w]:
                await call(client, sc["tool"], a)
            replies = [await call(client, sc["tool"], a) for a in mcp_args[w:]]
            row["mcp"] = _stats([r.client_ms for r in replies])
            row["server_reported_wall_ms_median"] = round(
                statistics.median(r.envelope["cost"]["wall_ms"] for r in replies), 4
            )
            row["response_chars_median"] = int(statistics.median(r.chars for r in replies))
            row["cache_hits"] = sum(r.envelope["cost"]["cache_hit"] for r in replies)
            row["refusals"] = sum(not r.envelope["ok"] for r in replies)
            if "library" in row:
                row["mcp_minus_library_median_ms"] = round(row["mcp"]["median_ms"] - row["library"]["median_ms"], 4)
            row["mcp_minus_tool_median_ms"] = round(row["mcp"]["median_ms"] - row["tool"]["median_ms"], 4)
            rows.append(row)

    starts = []
    for _ in range(3):
        start = time.perf_counter()
        async with connect("stdio") as client:
            starts.append(1000.0 * (time.perf_counter() - start))
            await call(client, "describe_model", {})
    return {
        "repeats": {"fast": fast, "slow": slow, "warmup": warmup},
        "scenarios": rows,
        "server_start_ms": {"runs": [round(s, 1) for s in starts], "median": round(statistics.median(starts), 1)},
    }
