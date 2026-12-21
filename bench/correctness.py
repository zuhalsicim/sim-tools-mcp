# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Correctness: tool answers against direct calls of the library, on fixed cases.

Every comparison is exact (==) on numbers that went through the protocol as JSON. Direct calls use
cooling_surrogate's functions the way a script would; the HTTP comparison uses cooling-surrogate's own
FastAPI service on the same model, with MKL on one thread in its request threads too (bench/__init__.py).
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np

from cooling_surrogate import checks, data, metrics, model, monitor, physics, service
from sim_tools_mcp.tools import BUNDLE_DIR

from .cases import fixed_cases
from .clients import call

SWEEPS: tuple[dict[str, Any], ...] = (
    {"parameter": "mould_temp_c", "start": 20.0, "stop": 90.0, "points": 15},
    {"parameter": "thickness_mm", "start": 0.5, "stop": 5.0, "points": 10},
)


class Direct:
    """The library, called directly."""

    def __init__(self) -> None:
        self.net, self.meta = model.load(BUNDLE_DIR / "model")
        self.lo, self.hi = data.box_arrays(data.TRAIN_BOX)

    @staticmethod
    def params(args: dict[str, Any]) -> np.ndarray[Any, Any]:
        return np.array([[float(args[n]) for n in physics.PARAM_NAMES]])

    def guarded(self, p: np.ndarray[Any, Any]) -> dict[str, Any]:
        """What predict_cooling must do, written out: service.py's order of guards."""
        pred = model.predict(self.net, self.meta, p)
        verdicts = checks.run_all(pred, p)
        failed = [[n for n, bad in verdicts.items() if bad[i]] for i in range(p.shape[0])]
        outside = monitor.out_of_box(p, self.lo, self.hi)
        reason = ["out_of_box" if o else ("physics_check" if f else None) for o, f in zip(outside, failed, strict=True)]
        t, fld, heat = pred.t_cool.copy(), pred.field.copy(), pred.heat.copy()
        rows = np.array([i for i, r in enumerate(reason) if r], dtype=int)
        if rows.size:
            sol = physics.solve(p[rows])
            t[rows], fld[rows], heat[rows] = sol.t_cool, sol.field, sol.heat
        return {"t": t, "field": fld, "heat": heat, "reason": reason, "outside": outside, "failed": failed}


class Tally:
    def __init__(self) -> None:
        self.checked: Counter[str] = Counter()
        self.equal: Counter[str] = Counter()
        self.mismatches: list[dict[str, Any]] = []

    def same(self, name: str, label: str, got: Any, want: Any) -> None:
        self.checked[name] += 1
        if got == want:
            self.equal[name] += 1
        else:
            self.mismatches.append(
                {"comparison": name, "case": label, "got": repr(got)[:200], "want": repr(want)[:200]}
            )

    def report(self) -> dict[str, Any]:
        return {
            "comparisons": {k: {"checked": self.checked[k], "equal": self.equal[k]} for k in self.checked},
            "checked": sum(self.checked.values()),
            "equal": sum(self.equal.values()),
            "mismatches": self.mismatches,
        }


async def run(client: Any) -> dict[str, Any]:
    direct = Direct()
    http = _service_client()
    tally = Tally()
    cases = fixed_cases()
    for case in cases:
        label, args = case["label"], case["args"]
        p = direct.params(args)

        # run_solver against physics.solve
        sol = physics.solve(p)
        r = (await call(client, "run_solver", {**args, "include_profile": True})).envelope
        a = r["answer"]
        tally.same(
            "run_solver = physics.solve",
            label,
            (a["cooling_time_s"], a["heat_removed_kj_m2"], a["profile"]["temperatures_c"]),
            (float(sol.t_cool[0]), float(sol.heat[0, -1] / 1e3), sol.field[0].tolist()),
        )
        solver_id = r["result_id"]

        # predict_cooling against the guarded path written out
        g = direct.guarded(p)
        r = (await call(client, "predict_cooling", {**args, "include_profile": True})).envelope
        a = r["answer"]
        tally.same(
            "predict_cooling = library guard and fallback",
            label,
            (
                a["cooling_time_s"],
                a["heat_removed_kj_m2"],
                a["profile"]["temperatures_c"],
                a["source"],
                a["fallback_reason"],
                a["outside_training_box"],
                a["surrogate_failed_checks"],
            ),
            (
                float(g["t"][0]),
                float(g["heat"][0, -1] / 1e3),
                g["field"][0].tolist(),
                "solver" if g["reason"][0] else "surrogate",
                g["reason"][0],
                g["outside"][0],
                g["failed"][0],
            ),
        )
        predict_id = r["result_id"]

        # predict_cooling against cooling-surrogate's HTTP service
        h = http.post("/v1/cooling-time", json=args).json()
        tally.same(
            "predict_cooling = cooling-surrogate HTTP service",
            label,
            (
                a["cooling_time_s"],
                a["heat_removed_kj_m2"],
                a["source"],
                a["fallback_reason"],
                a["outside_training_box"],
                a["surrogate_failed_checks"],
            ),
            (
                h["cooling_time_s"],
                h["heat_removed_kj_m2"],
                h["source"],
                h["fallback_reason"],
                h["out_of_box"],
                h["failed_checks"],
            ),
        )

        # compare_with_solver against metrics.errors (or withheld when solver must answer)
        pred = model.predict(direct.net, direct.meta, p)
        err = metrics.errors(pred, data.Split(inputs=p, t_cool=sol.t_cool, field=sol.field, heat=sol.heat))
        a = (await call(client, "compare_with_solver", args)).envelope["answer"]
        if g["reason"][0] is None:
            e = a["surrogate_error"]
            tally.same(
                "compare_with_solver = metrics.errors",
                label,
                (
                    a["solver"]["cooling_time_s"],
                    a["surrogate"]["cooling_time_s"],
                    e["cooling_time_rel"],
                    e["profile_rmse_k"],
                    e["profile_max_k"],
                    e["heat_max_frac"],
                ),
                (
                    float(sol.t_cool[0]),
                    float(pred.t_cool[0]),
                    float(err["t_cool_rel_error"][0]),
                    float(err["field_rmse_k"][0]),
                    float(err["field_max_error_k"][0]),
                    float(err["heat_error_frac"][0]),
                ),
            )
        else:
            tally.same(
                "compare_with_solver = metrics.errors",
                label,
                (
                    a["solver"]["cooling_time_s"],
                    a["solver"]["heat_removed_kj_m2"],
                    a["source"],
                    a["fallback_reason"],
                    a["predict_cooling_would_use"],
                    a["surrogate"],
                    a["surrogate_error"],
                ),
                (
                    float(sol.t_cool[0]),
                    float(sol.heat[0, -1] / 1e3),
                    "solver",
                    g["reason"][0],
                    "solver",
                    None,
                    None,
                ),
            )

        # check_physics against checks.run_all on the same outputs
        pairs: tuple[tuple[str, Any], ...] = (
            (solver_id, sol),
            (predict_id, model.Prediction(g["t"], g["field"], g["heat"])),
        )
        for rid, outputs in pairs:
            a = (await call(client, "check_physics", {"result_id": rid})).envelope["answer"]
            want = {n: int(v.sum()) for n, v in checks.run_all(outputs, p).items()}
            got = {n: c["violated_cases"] for n, c in a["checks"].items()}
            tally.same("check_physics = checks.run_all", label, got, want)

    batch_vs_single = []
    for sweep in SWEEPS:
        fixed = {n: v for n, v in cases[-2]["args"].items() if n != sweep["parameter"]}
        r = (await call(client, "sweep_parameter", {**fixed, **sweep})).envelope["answer"]
        values = np.linspace(float(sweep["start"]), float(sweep["stop"]), int(sweep["points"]))
        p = np.repeat(direct.params({**fixed, sweep["parameter"]: 0.0}), int(sweep["points"]), axis=0)
        p[:, physics.PARAM_NAMES.index(str(sweep["parameter"]))] = values
        g = direct.guarded(p)
        label = f"sweep {sweep['parameter']}"
        tally.same(
            "sweep_parameter = library guard on the batch",
            label,
            (r["values"], r["cooling_time_s"], r["fallback_reason"], r["outside_training_box"]),
            (values.tolist(), g["t"].tolist(), g["reason"], g["outside"]),
        )
        # The same points one by one: batching changes the floating-point path, measure by how much.
        for v, t_batch in zip(values, r["cooling_time_s"], strict=True):
            single = (await call(client, "predict_cooling", {**fixed, sweep["parameter"]: float(v)})).envelope
            batch_vs_single.append(
                abs(t_batch - single["answer"]["cooling_time_s"]) / single["answer"]["cooling_time_s"]
            )

    out = tally.report()
    out["cases"] = [{"label": c["label"], "args": c["args"]} for c in cases]
    out["sweeps"] = list(SWEEPS)
    out["sweep_vs_single_point_max_rel_diff"] = float(max(batch_vs_single))
    return out


def _service_client() -> Any:
    from fastapi.testclient import TestClient

    return TestClient(service.create_app(BUNDLE_DIR))


async def determinism(first: Any, second: Any) -> dict[str, Any]:
    """Same calls in two server processes, and twice in one: answers and result ids byte for byte."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for case in fixed_cases():
        calls.append(("run_solver", case["args"]))
        calls.append(("predict_cooling", {**case["args"], "include_profile": True}))
    fixed = {n: v for n, v in fixed_cases()[-2]["args"].items() if n != "mould_temp_c"}
    calls.append(("sweep_parameter", {**fixed, **SWEEPS[0]}))

    def key(env: dict[str, Any]) -> str:
        return json.dumps({"result_id": env.get("result_id"), "answer": env.get("answer")}, sort_keys=True)

    a1 = [key((await call(first, t, args)).envelope) for t, args in calls]
    repeat = [(await call(first, t, args)).envelope for t, args in calls]
    a2 = [key((await call(second, t, args)).envelope) for t, args in calls]
    return {
        "calls": len(calls),
        "same_in_second_process": sum(x == y for x, y in zip(a1, a2, strict=True)),
        "same_when_repeated": sum(x == key(y) for x, y in zip(a1, repeat, strict=True)),
        "repeats_served_from_store": sum(e["cost"]["cache_hit"] for e in repeat),
        "solver_runs_on_repeat": sum(e["cost"]["solver_runs"] for e in repeat),
    }
