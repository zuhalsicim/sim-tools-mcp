# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""The six physics-gated simulation tool handlers and their ToolSpec registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel

from cooling_surrogate import data, metrics, model, physics

from .engine import EngineState
from .schemas import (
    LIBRARY,
    MAX_SWEEP_POINTS,
    PARAMS,
    CheckArgs,
    CompareArgs,
    Cost,
    DescribeArgs,
    PredictArgs,
    Refusal,
    SolverArgs,
    SweepArgs,
)
from .store import CHECK_LIMITS, Outputs, check_values


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str
    args: type[BaseModel]
    handler: Callable[..., tuple[dict[str, Any], Outputs | None]]
    stores: bool


def _profile(thickness_mm: float, t_cool: float, field_c: np.ndarray[Any, Any]) -> dict[str, Any]:
    return {
        "positions_mm": np.linspace(0.0, thickness_mm / 2.0, model.N_NODES).tolist(),
        "times_s": (physics.FRACTIONS * t_cool).tolist(),
        "temperatures_c": field_c.tolist(),
        "layout": "temperatures_c[i][j]: time i, position j (0 is the mid-plane, the last is the face)",
    }


def _describe(tb: EngineState, _args: DescribeArgs, _cost: Cost) -> tuple[dict[str, Any], None]:
    answer = {
        "problem": (
            "1D cooling of a moulded polymer wall against the mould, with latent heat of crystallisation. "
            "Cooling time is the time until the mid-plane reaches the ejection temperature."
        ),
        "inputs": {name: p.schema() for name, p in PARAMS.items()},
        "fixed": {
            "ejection_temp_c": physics.T_EJECT,
            "density_kg_m3": physics.RHO,
            "heat_capacity_j_kgk": physics.CP,
            "crystallisation_temp_c": physics.T_CRYST,
        },
        "outputs": {
            "cooling_time_s": "time until the mid-plane reaches the ejection temperature, s",
            "heat_removed_kj_m2": "heat that left through each face by the cooling time, kJ/m^2",
        },
        "model": {
            "name": tb.info.get("name"),
            "version": tb.info["model_version"],
            "dataset_version": tb.info.get("dataset_version"),
            "weights_sha256": tb.info["weights_sha256"],
            "gate_decision": tb.info.get("gate_decision"),
        },
        "solver": {
            "method": "vertex-centred finite volumes, Crank-Nicolson after 4 backward-Euler steps",
            "cells_across_half_wall": physics.N_CELLS,
            "steps_to_cooling_time": physics.STEPS_TO_EJECT,
        },
        "library": LIBRARY,
        "physics_checks": {
            name: {"limit": lim, "unit": unit, "meaning": text} for name, (lim, unit, text) in CHECK_LIMITS.items()
        },
        "routing": (
            "predict_cooling and sweep_parameter answer with the surrogate only when every input is inside "
            "the training box and the surrogate's answer passes all five physics checks; otherwise the "
            "solver answers and the answer says why. compare_with_solver follows the same rule and omits "
            "surrogate numbers whenever an input is outside the training box or a physics check fails. "
            "The surrogate never answers outside the training box."
        ),
        "limits": {"max_sweep_points": MAX_SWEEP_POINTS, "result_store_size": tb.store_size},
    }
    return answer, None


def _solver(tb: EngineState, args: SolverArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
    params = args.as_array()
    sol = tb._solve(params, cost)
    answer: dict[str, Any] = {
        "inputs": args.inputs(),
        "cooling_time_s": float(sol.t_cool[0]),
        "heat_removed_kj_m2": float(sol.heat[0, -1] / 1e3),
        "source": "solver",
    }
    if args.include_profile:
        answer["profile"] = _profile(args.thickness_mm, float(sol.t_cool[0]), sol.field[0])
    return answer, Outputs(params, sol.t_cool, sol.field, sol.heat)


def _route(tb: EngineState, params: np.ndarray[Any, Any], on_out_of_box: str, cost: Cost) -> dict[str, Any]:
    """The guard shared by predict_cooling and sweep_parameter, the same order as service.py."""
    outside = tb.outside(params)
    if on_out_of_box == "refuse" and any(outside):
        rows_list = [i for i, o in enumerate(outside) if o]
        names = sorted({n for o in outside for n in o})
        raise Refusal(
            "outside_training_box",
            f"{len(rows_list)} of {len(outside)} cases have inputs outside the training box: " + ", ".join(names),
            "Call again with on_out_of_box='solver' to let the solver answer, or use run_solver.",
            {"cases": rows_list, "training_box": tb.box()},
        )
    pred, failed = tb._surrogate(params, cost)
    reason = ["out_of_box" if o else ("physics_check" if f else None) for o, f in zip(outside, failed, strict=True)]
    t_cool, fld, heat = pred.t_cool.copy(), pred.field.copy(), pred.heat.copy()
    rows = np.array([i for i, r in enumerate(reason) if r], dtype=int)
    if rows.size:
        sol = tb._solve(params[rows], cost)
        t_cool[rows], fld[rows], heat[rows] = sol.t_cool, sol.field, sol.heat
    return {
        "outside": outside,
        "failed": failed,
        "reason": reason,
        "source": ["solver" if r else "surrogate" for r in reason],
        "outputs": Outputs(params, t_cool, fld, heat),
    }


def _predict(tb: EngineState, args: PredictArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
    r = _route(tb, args.as_array(), args.on_out_of_box, cost)
    out: Outputs = r["outputs"]
    answer: dict[str, Any] = {
        "inputs": args.inputs(),
        "cooling_time_s": float(out.t_cool[0]),
        "heat_removed_kj_m2": float(out.heat[0, -1] / 1e3),
        "source": r["source"][0],
        "fallback_reason": r["reason"][0],
        "outside_training_box": r["outside"][0],
        "surrogate_failed_checks": r["failed"][0],
        "model_version": tb.info["model_version"],
    }
    if args.include_profile:
        answer["profile"] = _profile(args.thickness_mm, float(out.t_cool[0]), out.field[0])
    return answer, out


def _sweep(tb: EngineState, args: SweepArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
    values, params = args.grid()
    r = _route(tb, params, args.on_out_of_box, cost)
    out: Outputs = r["outputs"]
    fixed = {n: float(getattr(args, n)) for n in physics.PARAM_NAMES if n != args.parameter}
    answer: dict[str, Any] = {
        "parameter": args.parameter,
        "unit": PARAMS[args.parameter].unit,
        "fixed_inputs": fixed,
        "values": values.tolist(),
        "cooling_time_s": out.t_cool.tolist(),
        "source": r["source"],
        "fallback_reason": r["reason"],
        "outside_training_box": r["outside"],
        "counts": {"surrogate": r["source"].count("surrogate"), "solver": r["source"].count("solver")},
        "model_version": tb.info["model_version"],
    }
    return answer, out


def _withheld_compare(
    tb: EngineState,
    args: CompareArgs,
    solver_out: dict[str, float],
    *,
    fallback_reason: str,
    outside: list[str],
    failed_checks: list[str],
    note: str,
) -> dict[str, Any]:
    """The out-of-box and failed-physics answers: solver numbers only, same shape."""
    return {
        "inputs": args.inputs(),
        "source": "solver",
        "fallback_reason": fallback_reason,
        "outside_training_box": outside,
        "predict_cooling_would_use": "solver",
        "solver": solver_out,
        "surrogate": None,
        "surrogate_error": None,
        "surrogate_failed_checks": failed_checks,
        "model_version": tb.info["model_version"],
        "note": note,
    }


def _compare(tb: EngineState, args: CompareArgs, cost: Cost) -> tuple[dict[str, Any], None]:
    params = args.as_array()
    outside = tb.outside(params)[0]
    if args.on_out_of_box == "refuse" and outside:
        raise Refusal(
            "outside_training_box",
            f"1 of 1 cases have inputs outside the training box: {', '.join(sorted(outside))}",
            "Call again with on_out_of_box='solver' to let the solver answer, or use run_solver.",
            {"cases": [0], "training_box": tb.box()},
        )
    sol = tb._solve(params, cost)
    solver_out = {"cooling_time_s": float(sol.t_cool[0]), "heat_removed_kj_m2": float(sol.heat[0, -1] / 1e3)}
    if outside:
        return (
            _withheld_compare(
                tb,
                args,
                solver_out,
                fallback_reason="out_of_box",
                outside=outside,
                failed_checks=[],
                note="Surrogate omitted because inputs are outside the training box; use the solver answer.",
            ),
            None,
        )

    pred, failed = tb._surrogate(params, cost)
    if failed[0]:
        return (
            _withheld_compare(
                tb,
                args,
                solver_out,
                fallback_reason="physics_check",
                outside=[],
                failed_checks=failed[0],
                note="Surrogate omitted because its prediction failed a physics check; use the solver answer.",
            ),
            None,
        )

    truth = data.Split(inputs=params, t_cool=sol.t_cool, field=sol.field, heat=sol.heat)
    err = metrics.errors(pred, truth)
    answer = {
        "inputs": args.inputs(),
        "source": "solver",
        "fallback_reason": None,
        "outside_training_box": [],
        "predict_cooling_would_use": "surrogate",
        "solver": solver_out,
        "surrogate": {
            "cooling_time_s": float(pred.t_cool[0]),
            "heat_removed_kj_m2": float(pred.heat[0, -1] / 1e3),
            "failed_checks": [],
        },
        "surrogate_error": {
            "cooling_time_rel": float(err["t_cool_rel_error"][0]),
            "profile_rmse_k": float(err["field_rmse_k"][0]),
            "profile_max_k": float(err["field_max_error_k"][0]),
            "heat_max_frac": float(err["heat_error_frac"][0]),
        },
        "surrogate_failed_checks": [],
        "model_version": tb.info["model_version"],
        "note": "Diagnostic only: the answer to use is the solver's.",
    }
    return answer, None


def _check(tb: EngineState, args: CheckArgs, _cost: Cost) -> tuple[dict[str, Any], None]:
    stored = tb.stored(args.result_id)
    if stored is None:
        raise Refusal(
            "unknown_result_id",
            f"no stored answer with result_id {args.result_id}",
            f"The store keeps the last {tb.store_size:,} answers; call the tool that made it again to get a fresh id.",
        )
    values = check_values(stored.outputs)
    report = {}
    for name, (limit, unit, meaning) in CHECK_LIMITS.items():
        v = values[name]
        worst = float(v.max())
        report[name] = {
            "violated_cases": int(np.sum(~(v <= limit))),  # as in checks.py: NaN is a violation
            "worst": worst if np.isfinite(worst) else None,  # the server sends strict JSON
            "limit": limit,
            "unit": unit,
            "meaning": meaning,
        }
    answer = {
        "result_id": args.result_id,
        "tool": stored.tool,
        "cases": int(stored.outputs.params.shape[0]),
        "all_passed": all(c["violated_cases"] == 0 for c in report.values()),
        "checks": report,
    }
    return answer, None


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            "describe_model",
            "Describe the model and its limits",
            "What the simulation computes, every input with its unit, allowed range and training box, the "
            "served model version and hashes, the physics checks and how answers are routed. Costs nothing; "
            "call it first.",
            DescribeArgs,
            _describe,
            stores=False,
        ),
        ToolSpec(
            "run_solver",
            "Run the finite-volume solver",
            "Cooling time and heat removed for one case from the finite-volume solver (verified against the "
            "exact series solution). The reference answer, but about a thousand times slower than the "
            "surrogate; cost.wall_ms says how long it took.",
            SolverArgs,
            _solver,
            stores=True,
        ),
        ToolSpec(
            "predict_cooling",
            "Ask the surrogate, with solver fallback",
            "Fast cooling time and heat removed for one case. The surrogate answers only inside its training "
            "box and only if its answer passes all five physics checks; otherwise the solver answers and "
            "fallback_reason says why. source names who answered.",
            PredictArgs,
            _predict,
            stores=True,
        ),
        ToolSpec(
            "sweep_parameter",
            "Sweep one input",
            "Cooling time over an even grid of one input, the other five fixed, in one call: give the five "
            "fixed inputs and leave the swept one out. Each point is routed like predict_cooling; out-of-box "
            "points are solved together in one solver batch.",
            SweepArgs,
            _sweep,
            stores=True,
        ),
        ToolSpec(
            "check_physics",
            "Check an answer against physics",
            "Run the five physics checks (bounds, monotone cooling, coolest at the face, energy balance, "
            "ejection at the cooling time) on an answer given by result_id, with the worst value of each "
            "against its limit.",
            CheckArgs,
            _check,
            stores=False,
        ),
        ToolSpec(
            "compare_with_solver",
            "Compare surrogate and solver",
            "Compare the surrogate against the solver on one case when every input is inside the training box "
            "and the surrogate passes all five physics checks. Outside the training box or on a failed check, "
            "surrogate values and errors are omitted and only the solver answer is returned (or refused with "
            "on_out_of_box='refuse'). For trust checks, not for answers: it always pays for a solver run "
            "unless refused.",
            CompareArgs,
            _compare,
            stores=False,
        ),
    )
}
