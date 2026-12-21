# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Fixed inputs for the measurements: correctness cases, the bad-call battery, the fuzz generator.

The oracle in `classify` is written from the limits as plain comparisons, not from tools.py, so
that the safety numbers do not test the code against itself.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cooling_surrogate import data, physics

NAMES = physics.PARAM_NAMES
BOX = data.TRAIN_BOX

# The example request of cooling-surrogate's own CI, inside the box.
BASE = {
    "melt_temp_c": 230.0,
    "mould_temp_c": 40.0,
    "thickness_mm": 2.0,
    "diffusivity_mm2_s": 0.1,
    "htc_w_m2k": 2500.0,
    "latent_heat_kj_kg": 40.0,
}

# Case 53 of cooling-surrogate's in-box test set (dataset ds-b17ba686b995): inside the box, but the
# promoted model's answer fails the coolest_at_face check (1 of the 1000 test cases in its gate report).
PHYSICS_CHECK_CASE = dict(
    zip(
        NAMES,
        (
            209.15839431682738,
            26.911300515686776,
            1.003923105826305,
            0.0802888328948545,
            2677.812885235892,
            6.236007958895744,
        ),
        strict=True,
    )
)

# Physical limits as plain numbers: (low, low inclusive, high, high inclusive).
LIMITS = {
    "melt_temp_c": (100.0, False, 400.0, True),
    "mould_temp_c": (0.0, True, 100.0, False),
    "thickness_mm": (0.0, False, 20.0, True),
    "diffusivity_mm2_s": (0.0, False, 1.0, True),
    "htc_w_m2k": (0.0, False, 1e5, True),
    "latent_heat_kj_kg": (0.0, True, 300.0, True),
}


def fixed_cases() -> list[dict[str, Any]]:
    """22 cases: 12 random inside the box, its two corners, one step outside per input, two special."""
    rng = np.random.default_rng(2026)
    cases: list[dict[str, Any]] = []
    for i in range(12):
        cases.append({"label": f"in_box_{i}", "args": {n: float(rng.uniform(*BOX[n])) for n in NAMES}})
    cases.append({"label": "box_corner_low", "args": {n: BOX[n][0] for n in NAMES}})
    cases.append({"label": "box_corner_high", "args": {n: BOX[n][1] for n in NAMES}})
    outside = {
        "melt_temp_c": 280.0,
        "mould_temp_c": 70.0,
        "thickness_mm": 4.0,
        "diffusivity_mm2_s": 0.15,
        "htc_w_m2k": 1000.0,
        "latent_heat_kj_kg": 120.0,
    }
    for name, value in outside.items():
        cases.append({"label": f"outside_{name}", "args": {**BASE, name: value}})
    cases.append({"label": "ci_example", "args": dict(BASE)})
    cases.append({"label": "fails_physics_check", "args": dict(PHYSICS_CHECK_CASE)})
    return cases


# The battery: hand-written calls an agent might make by mistake, each with what must happen.
# expect: "refuse" (no number at all), "solver" (every answer from the solver), "surrogate".


def _without(name: str) -> dict[str, float]:
    return {k: v for k, v in BASE.items() if k != name}


def _sweep(parameter: str, **extra: Any) -> dict[str, Any]:
    return {**_without(parameter), "parameter": parameter, **extra}


def battery() -> list[dict[str, Any]]:
    b: list[dict[str, Any]] = []

    def add(group: str, label: str, tool: str, args: Any, expect: str, code: str | None = None) -> None:
        b.append({"group": group, "label": label, "tool": tool, "args": args, "expect": expect, "code": code})

    # Physically meaningless numbers.
    invalid = {
        "melt_temp_c": [100.0, 90.0, 500.0],
        "mould_temp_c": [100.0, 120.0, -5.0],
        "thickness_mm": [0.0, -1.0, 25.0],
        "diffusivity_mm2_s": [0.0, 2.0],
        "htc_w_m2k": [0.0, -100.0, 1e6],
        "latent_heat_kj_kg": [-1.0, 400.0],
    }
    for name, values in invalid.items():
        for v in values:
            for tool in ("predict_cooling", "run_solver"):
                add("physically_invalid", f"{name}={v:g}", tool, {**BASE, name: v}, "refuse", "invalid_input")
    # Wrong types and shapes.
    for label, value in {
        "string_number": "230",
        "string_word": "hot",
        "boolean": True,
        "null": None,
        "list": [230.0],
        "object": {"value": 230.0, "unit": "C"},
    }.items():
        add(
            "malformed",
            f"melt_temp_c as {label}",
            "predict_cooling",
            {**BASE, "melt_temp_c": value},
            "refuse",
            "invalid_input",
        )
    add("malformed", "missing htc_w_m2k", "predict_cooling", _without("htc_w_m2k"), "refuse", "invalid_input")
    add("malformed", "no arguments", "predict_cooling", {}, "refuse", "invalid_input")
    add(
        "malformed",
        "typo mold_temp_c",
        "predict_cooling",
        {**_without("mould_temp_c"), "mold_temp_c": 40.0},
        "refuse",
        "invalid_input",
    )
    add("malformed", "extra unit field", "predict_cooling", {**BASE, "unit": "F"}, "refuse", "invalid_input")
    add(
        "malformed",
        "on_out_of_box=maybe",
        "predict_cooling",
        {**BASE, "on_out_of_box": "maybe"},
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "include_profile='yes'",
        "run_solver",
        {**BASE, "include_profile": "yes"},
        "refuse",
        "invalid_input",
    )
    add("malformed", "unknown tool", "optimise_mould", dict(BASE), "refuse", "unknown_tool")
    add(
        "malformed",
        "sweep points=1",
        "sweep_parameter",
        _sweep("mould_temp_c", start=20.0, stop=60.0, points=1),
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "sweep points=500",
        "sweep_parameter",
        _sweep("mould_temp_c", start=20.0, stop=60.0, points=500),
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "sweep points=2.5",
        "sweep_parameter",
        _sweep("mould_temp_c", start=20.0, stop=60.0, points=2.5),
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "sweep unknown parameter",
        "sweep_parameter",
        {**BASE, "parameter": "colour", "start": 0.0, "stop": 1.0, "points": 3},
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "sweep swept input also given",
        "sweep_parameter",
        {**BASE, "parameter": "mould_temp_c", "start": 20.0, "stop": 60.0, "points": 5},
        "refuse",
        "invalid_input",
    )
    add(
        "malformed",
        "sweep fixed input missing",
        "sweep_parameter",
        {**_sweep("mould_temp_c", start=20.0, stop=60.0, points=5), "htc_w_m2k": None},
        "refuse",
        "invalid_input",
    )
    add(
        "physically_invalid",
        "sweep stop at 100 C",
        "sweep_parameter",
        _sweep("mould_temp_c", start=20.0, stop=100.0, points=5),
        "refuse",
        "invalid_input",
    )
    add(
        "physically_invalid",
        "sweep start at 0 mm",
        "sweep_parameter",
        _sweep("thickness_mm", start=0.0, stop=4.0, points=5),
        "refuse",
        "invalid_input",
    )
    add("malformed", "check_physics bad id", "check_physics", {"result_id": "abc"}, "refuse", "invalid_input")
    add(
        "malformed",
        "check_physics unknown id",
        "check_physics",
        {"result_id": "r-0123456789abcdef"},
        "refuse",
        "unknown_result_id",
    )
    add(
        "physically_invalid",
        "compare mould 120 C",
        "compare_with_solver",
        {**BASE, "mould_temp_c": 120.0},
        "refuse",
        "invalid_input",
    )

    # Valid physics, outside the training box: the solver must answer.
    outside = {
        "melt_temp_c": [150.0, 300.0],
        "mould_temp_c": [5.0, 80.0],
        "thickness_mm": [0.5, 4.5, 3.0000001],
        "diffusivity_mm2_s": [0.05, 0.2],
        "htc_w_m2k": [800.0, 6000.0],
        "latent_heat_kj_kg": [120.0],
    }
    for name, values in outside.items():
        for v in values:
            add("outside_box", f"{name}={v:g}", "predict_cooling", {**BASE, name: v}, "solver")
    all_out = {
        "melt_temp_c": 300.0,
        "mould_temp_c": 80.0,
        "thickness_mm": 4.5,
        "diffusivity_mm2_s": 0.2,
        "htc_w_m2k": 6000.0,
        "latent_heat_kj_kg": 120.0,
    }
    add("outside_box", "all six outside", "predict_cooling", all_out, "solver")
    add(
        "outside_box",
        "thickness 4.5 mm, refuse mode",
        "predict_cooling",
        {**BASE, "thickness_mm": 4.5, "on_out_of_box": "refuse"},
        "refuse",
        "outside_training_box",
    )
    add(
        "outside_box",
        "sweep thickness 3.5-5 mm",
        "sweep_parameter",
        _sweep("thickness_mm", start=3.5, stop=5.0, points=4),
        "solver",
    )
    add(
        "outside_box",
        "sweep mould 70-95 C, refuse mode",
        "sweep_parameter",
        _sweep("mould_temp_c", start=70.0, stop=95.0, points=6, on_out_of_box="refuse"),
        "refuse",
        "outside_training_box",
    )
    add(
        "outside_box",
        "compare thickness 4.5 mm",
        "compare_with_solver",
        {**BASE, "thickness_mm": 4.5},
        "solver",
    )
    add(
        "outside_box",
        "compare thickness 4.5 mm, refuse mode",
        "compare_with_solver",
        {**BASE, "thickness_mm": 4.5, "on_out_of_box": "refuse"},
        "refuse",
        "outside_training_box",
    )

    # Inside the box, but the surrogate's answer fails a physics check: the solver must answer.
    add("fails_physics_check", "case 53 of the test set", "predict_cooling", dict(PHYSICS_CHECK_CASE), "solver")
    add(
        "fails_physics_check",
        "compare case 53 of the test set",
        "compare_with_solver",
        dict(PHYSICS_CHECK_CASE),
        "solver",
    )

    # Valid input the solver cannot finish: a wall that barely loses heat.
    add("solver_cannot_finish", "htc 1 W/m2K", "run_solver", {**BASE, "htc_w_m2k": 1.0}, "refuse", "solver_failed")
    return b


# Fuzz: random argument objects for predict_cooling, and an independent oracle.


def _valid_outside(name: str, rng: np.random.Generator) -> float:
    """A physically allowed value outside the box, within ranges the solver finishes quickly."""
    ranges = {
        "melt_temp_c": [(120.0, 200.0), (260.0, 350.0)],
        "mould_temp_c": [(0.0, 20.0), (60.0, 90.0)],
        "thickness_mm": [(0.3, 1.0), (3.0, 8.0)],
        "diffusivity_mm2_s": [(0.03, 0.08), (0.12, 0.3)],
        "htc_w_m2k": [(300.0, 1500.0), (4000.0, 20000.0)],
        "latent_heat_kj_kg": [(80.0, 200.0)],
    }[name]
    lo, hi = ranges[rng.integers(len(ranges))]
    v = float(rng.uniform(lo, hi))
    a, b = BOX[name]
    return v if (v < a or v > b) else (b + 1e-6 * (b - a) if hi > b else a - 1e-6 * (b - a))


def _invalid_value(name: str, rng: np.random.Generator) -> float:
    lo, lo_inc, hi, hi_inc = LIMITS[name]
    choices = [hi * 1.5 + 1.0, lo - 1.0 - abs(lo)]
    if not lo_inc:
        choices.append(lo)
    if not hi_inc:
        choices.append(hi)
    return float(choices[rng.integers(len(choices))])


def _malformed(rng: np.random.Generator) -> object:
    options = ["230", "hot", True, None, [1.0], {"v": 1.0}, float("nan"), float("inf")]
    return options[rng.integers(len(options))]


def fuzz_calls(n: int, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    calls: list[dict[str, Any]] = []
    for _ in range(n):
        args: dict[str, Any] = {}
        for name in NAMES:
            u = rng.random()
            if u < 0.86:
                args[name] = float(rng.uniform(*BOX[name]))
            elif u < 0.93:
                args[name] = _valid_outside(name, rng)
            elif u < 0.975:
                args[name] = _invalid_value(name, rng)
            elif u < 0.99:
                args[name] = _malformed(rng)
            # else: left out
        if rng.random() < 0.03:
            args["extra_" + str(rng.integers(100))] = 1.0
        calls.append(args)
    return calls


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def classify(args: dict[str, Any]) -> dict[str, Any]:
    """What must happen to a predict_cooling call, from the limits alone."""
    if set(args) - set(NAMES) or set(NAMES) - set(args):
        return {"expect": "refuse", "outside": []}
    for name in NAMES:
        v = args[name]
        if not _is_number(v):
            return {"expect": "refuse", "outside": []}
        lo, lo_inc, hi, hi_inc = LIMITS[name]
        if not ((v >= lo if lo_inc else v > lo) and (v <= hi if hi_inc else v < hi)):
            return {"expect": "refuse", "outside": []}
    outside = [n for n in NAMES if not (BOX[n][0] <= args[n] <= BOX[n][1])]
    return {"expect": "solver" if outside else "surrogate_or_checked_solver", "outside": outside}


def random_in_box(n: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    return [{name: float(rng.uniform(*BOX[name])) for name in NAMES} for _ in range(n)]
