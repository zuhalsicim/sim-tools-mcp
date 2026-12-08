# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""End-to-end: the scripted agent answers the design questions over stdio, one fresh server per run."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from .agent import PLANS, QUESTIONS, Agent, Question, truth_mould_temp
from .clients import connect


async def run_one(question: Question, plan: str, transport: str = "stdio") -> dict[str, Any]:
    async with connect(transport) as client:
        agent = Agent(client)
        start = time.perf_counter()
        plan_for = {"sweep": agent.plan_sweep, "points": agent.plan_points, "solver": agent.plan_solver}
        result = await plan_for[plan](question)
        elapsed = 1000.0 * (time.perf_counter() - start)
    return {"plan": plan, **result, "session_ms": round(elapsed, 1), **agent.log.summary(), "log": agent.log.calls}


async def run(
    transport: str = "stdio",
    questions: Sequence[Question] = QUESTIONS,
    plans: Sequence[str] = PLANS,
) -> dict[str, Any]:
    out = []
    for q in questions:
        start = time.perf_counter()
        truth = truth_mould_temp(q)
        truth_ms = 1000.0 * (time.perf_counter() - start)
        runs = []
        for plan in plans:
            r = await run_one(q, plan, transport)
            r["error_c"] = None if r["answer_c"] is None else r["answer_c"] - truth
            r["within_resolution"] = r["answer_c"] is not None and -q.resolution_c < r["error_c"] <= 1e-9
            runs.append(r)
        out.append(
            {
                "question": q.name,
                "text": q.text,
                "fixed_inputs": q.fixed,
                "target_s": q.target_s,
                "search_c": [q.low_c, q.high_c],
                "resolution_c": q.resolution_c,
                "truth_c": truth,
                "truth_method": "bisection on cooling_surrogate.physics.solve to 1e-6 K, no tools",
                "truth_ms": round(truth_ms, 1),
                "runs": runs,
            }
        )
    return {"questions": out}
