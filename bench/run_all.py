# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Run every measurement and write results/*.json. The README's numbers are made from these files.

python -m bench.run_all             # the full run (a few minutes on one CPU)
python -m bench.run_all --quick     # small sizes, for CI; writes to another folder
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import anyio

from . import correctness, latency, safety, session
from .clients import connect

FULL = {"fuzz": 1000, "guard": 200, "latency_fast": 200, "latency_slow": 15}
QUICK = {"fuzz": 60, "guard": 10, "latency_fast": 20, "latency_slow": 3}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def write(out: Path, name: str, obj: dict[str, Any]) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    (out / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


async def main(out: Path, sizes: dict[str, int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    timings = {}

    t = time.perf_counter()
    log("correctness: fixed cases against direct library calls and the HTTP service")
    async with connect("stdio") as client:
        res = await correctness.run(client)
    async with connect("stdio") as first, connect("stdio") as second:
        res["determinism"] = await correctness.determinism(first, second)
    write(out, "correctness", res)
    timings["correctness_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    log("safety: battery, fuzz, guard with the promoted model and with the int8 copy")
    async with connect("stdio") as client:
        res = {"battery": await safety.run_battery(client)}
        res["fuzz"] = await safety.run_fuzz(client, sizes["fuzz"])
        res["guard_v1"] = await safety.run_guard(client, sizes["guard"])
    async with connect("stdio", int8=True) as client:
        res["guard_int8"] = await safety.run_guard(client, sizes["guard"])
    write(out, "safety", res)
    timings["safety_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    log("latency: library, tool layer, MCP over stdio")
    write(out, "latency", await latency.run(sizes["latency_fast"], sizes["latency_slow"]))
    timings["latency_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    log("agent session: two design questions, three plans each")
    write(out, "agent_session", await session.run())
    timings["agent_session_s"] = round(time.perf_counter() - t, 1)

    import numpy
    import torch

    write(
        out,
        "environment",
        {
            "sizes": sizes,
            "seconds": timings,
            "machine": platform.processor() or platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("mcp", "torch", "numpy", "scipy", "pydantic")},
            "torch_threads": torch.get_num_threads(),
            "numpy": numpy.__version__,
            "transport": "stdio, one server subprocess per connection",
        },
    )
    log(f"done: {timings}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    a = parser.parse_args()
    out = a.out or Path("quick-results" if a.quick else "results")
    anyio.run(main, out, QUICK if a.quick else FULL)
