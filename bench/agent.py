# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""A scripted agent: a deterministic MCP client that answers a design question with the tools.

No language model. It follows a fixed plan, reads only what the tools return, and keeps a log of
every call. That makes the session repeatable in CI and makes "how many calls did it take" a number.

The question: for a given part, what is the warmest mould temperature that keeps the cooling time at
or below a target? A warmer mould gives a better surface and less warpage but a longer cycle, so this
is a trade-off a process engineer actually asks about. Cooling time rises with mould temperature, so
the answer is one crossing point, found to a set resolution and then confirmed with the solver.

Three plans answer it:
  sweep   two sweep_parameter calls (coarse, then fine around the crossing), check_physics on the
          fine sweep, then run_solver on both sides of the crossing;
  points  bisection with one predict_cooling call per step, check_physics, run_solver on both sides;
  solver  bisection with run_solver only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cooling_surrogate import physics


@dataclass(frozen=True)
class Question:
    name: str
    text: str
    fixed: dict[str, float]  # the five inputs other than mould_temp_c
    target_s: float
    low_c: float
    high_c: float
    resolution_c: float = 0.05
    coarse_points: int = 0  # 1 K steps unless set

    def coarse(self) -> int:
        return self.coarse_points or round(self.high_c - self.low_c) + 1


@dataclass
class Log:
    calls: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        by_tool: dict[str, int] = {}
        for c in self.calls:
            by_tool[c["tool"]] = by_tool.get(c["tool"], 0) + 1
        return {
            "tool_calls": len(self.calls),
            "by_tool": by_tool,
            "refusals": sum(not c["ok"] for c in self.calls),
            "solver_runs": sum(c["cost"]["solver_runs"] for c in self.calls),
            "surrogate_evals": sum(c["cost"]["surrogate_evals"] for c in self.calls),
            "server_ms": round(sum(c["cost"]["wall_ms"] for c in self.calls), 3),
            "client_ms": round(sum(c["client_ms"] for c in self.calls), 3),
            "response_chars": sum(c["chars"] for c in self.calls),
        }


class Agent:
    def __init__(self, client: Any) -> None:
        self.client = client
        self.log = Log()
        self.fixed: dict[str, float] = {}

    async def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        result = await self.client.call_tool(tool, args)
        ms = 1000.0 * (time.perf_counter() - start)
        env: dict[str, Any] = result.structured_content
        self.log.calls.append(
            {
                "tool": tool,
                "args": args,
                "ok": env["ok"],
                "cost": env["cost"],
                "client_ms": round(ms, 3),
                "chars": len(result.content[0].text),
                "sources": _sources(env),
            }
        )
        if not env["ok"]:
            raise RuntimeError(f"{tool} refused: {env['refusal']['reason']}")
        return env

    async def cooling(self, mould_c: float, tool: str) -> tuple[float, dict[str, Any]]:
        env = await self.call(tool, {**self.fixed, "mould_temp_c": mould_c})
        return float(env["answer"]["cooling_time_s"]), env

    async def read_limits(self, q: Question) -> tuple[float, float]:
        """describe_model first: the search range must be allowed values of mould_temp_c."""
        info = (await self.call("describe_model", {}))["answer"]["inputs"]["mould_temp_c"]["allowed"]
        low = max(q.low_c, float(info["min"]))
        high = min(
            q.high_c,
            float(info["max"]) if info["max_inclusive"] else math.nextafter(float(info["max"]), -math.inf),
        )
        return low, high

    async def confirm(self, q: Question, below: float, above: float, step: float) -> tuple[float, dict[str, Any]]:
        """With the solver: cooling time at `below` meets the target and at `above` it does not."""
        checks = []
        for _ in range(20):
            t_below, _ = await self.cooling(below, "run_solver")
            if t_below > q.target_s:
                checks.append("stepped down")
                below, above = below - step, below
                continue
            t_above, _ = await self.cooling(above, "run_solver")
            if t_above <= q.target_s:
                checks.append("stepped up")
                below, above = above, above + step
                continue
            return below, {"solver_at_answer_s": t_below, "solver_at_next_s": t_above, "adjustments": checks}
        raise RuntimeError("could not confirm the crossing with the solver")

    async def plan_sweep(self, q: Question) -> dict[str, Any]:
        self.fixed = q.fixed
        low, high = await self.read_limits(q)
        coarse = (await self.call("sweep_parameter", self._sweep_args(low, high, q.coarse())))["answer"]
        k = _last_at_or_below(coarse["cooling_time_s"], q.target_s)
        if k is None or k == len(coarse["values"]) - 1:
            return {"answer_c": None, "note": "the target is not crossed in the range"}
        a, b = float(coarse["values"][k]), float(coarse["values"][k + 1])
        n_fine = round((b - a) / q.resolution_c) + 1
        fine_env = await self.call("sweep_parameter", self._sweep_args(a, b, n_fine))
        fine = fine_env["answer"]
        # The ends of the fine grid repeat coarse points; confirm() fixes an off-by-one step either way.
        j = min(_last_at_or_below(fine["cooling_time_s"], q.target_s) or 0, n_fine - 2)
        physics_ok = (await self.call("check_physics", {"result_id": fine_env["result_id"]}))["answer"]["all_passed"]
        step = float(fine["values"][1] - fine["values"][0])
        answer, proof = await self.confirm(q, float(fine["values"][j]), float(fine["values"][j + 1]), step)
        return {"answer_c": answer, "physics_checks_passed": physics_ok, **proof}

    async def plan_points(self, q: Question) -> dict[str, Any]:
        self.fixed = q.fixed
        low, high = await self.read_limits(q)
        t_low, _ = await self.cooling(low, "predict_cooling")
        t_high, _ = await self.cooling(high, "predict_cooling")
        if not (t_low <= q.target_s < t_high):
            return {"answer_c": None, "note": "the target is not crossed in the range"}
        last_ok_id = None
        while high - low > q.resolution_c:
            mid = 0.5 * (low + high)
            t_mid, env = await self.cooling(mid, "predict_cooling")
            if t_mid <= q.target_s:
                low, last_ok_id = mid, env["result_id"]
            else:
                high = mid
        physics_ok = None
        if last_ok_id is not None:
            physics_ok = (await self.call("check_physics", {"result_id": last_ok_id}))["answer"]["all_passed"]
        answer, proof = await self.confirm(q, low, high, high - low)
        return {"answer_c": answer, "physics_checks_passed": physics_ok, **proof}

    async def plan_solver(self, q: Question) -> dict[str, Any]:
        self.fixed = q.fixed
        low, high = await self.read_limits(q)
        t_low, _ = await self.cooling(low, "run_solver")
        t_high, _ = await self.cooling(high, "run_solver")
        if not (t_low <= q.target_s < t_high):
            return {"answer_c": None, "note": "the target is not crossed in the range"}
        while high - low > q.resolution_c:
            mid = 0.5 * (low + high)
            t_mid, _ = await self.cooling(mid, "run_solver")
            low, high = (mid, high) if t_mid <= q.target_s else (low, mid)
        return {"answer_c": low, "solver_brackets_the_target": True}

    def _sweep_args(self, start: float, stop: float, points: int) -> dict[str, Any]:
        return {**self.fixed, "parameter": "mould_temp_c", "start": start, "stop": stop, "points": points}


def _last_at_or_below(times: list[float], target: float) -> int | None:
    idx = [i for i, t in enumerate(times) if t <= target]
    return idx[-1] if idx else None


def _sources(env: dict[str, Any]) -> dict[str, int]:
    if not env["ok"]:
        return {}
    src = env["answer"].get("source")
    if isinstance(src, list):
        return {s: src.count(s) for s in sorted(set(src))}
    return {src: 1} if src else {}


def truth_mould_temp(q: Question, tol_c: float = 1e-6) -> float:
    """The exact crossing for this solver: bisection on cooling_surrogate.physics directly, no tools."""

    def t(mould: float) -> float:
        p = np.array(
            [
                [
                    q.fixed["melt_temp_c"],
                    mould,
                    q.fixed["thickness_mm"],
                    q.fixed["diffusivity_mm2_s"],
                    q.fixed["htc_w_m2k"],
                    q.fixed["latent_heat_kj_kg"],
                ]
            ]
        )
        return float(physics.solve(p).t_cool[0])

    low, high = q.low_c, q.high_c
    while high - low > tol_c:
        mid = 0.5 * (low + high)
        low, high = (mid, high) if t(mid) <= q.target_s else (low, mid)
    return low


PART = {
    "melt_temp_c": 230.0,
    "thickness_mm": 2.0,
    "diffusivity_mm2_s": 0.1,
    "htc_w_m2k": 2500.0,
    "latent_heat_kj_kg": 40.0,
}

QUESTIONS = (
    Question(
        "inside_box",
        "A 2 mm wall, melt 230 °C: what is the warmest mould temperature between 20 and 60 °C that keeps "
        "the cooling time at or below 8 s?",
        PART,
        target_s=8.0,
        low_c=20.0,
        high_c=60.0,
    ),
    Question(
        "leaves_box",
        "The same part with a 12 s cycle budget: what is the warmest mould temperature between 20 and 95 °C "
        "that keeps the cooling time at or below 12 s? The surrogate was trained up to 60 °C only.",
        PART,
        target_s=12.0,
        low_c=20.0,
        high_c=95.0,
    ),
)

PLANS = ("sweep", "points", "solver")
