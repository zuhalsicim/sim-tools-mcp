# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Typed process parameter definitions, Pydantic tool schemas, cost records, and structured refusals."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cooling_surrogate import data, physics

LIBRARY: dict[str, str] = {
    "name": "cooling-surrogate",
    "url": "https://github.com/zuhalsicim/cooling-surrogate",
    "commit": json.loads(Path(physics.__file__).with_name("UPSTREAM.json").read_text(encoding="utf-8"))["commit"],
}
BUNDLE_DIR = Path(__file__).parent / "model_v1"
MAX_SWEEP_POINTS = 101


@dataclass(frozen=True)
class Param:
    """One process input. The limits match cooling-surrogate's HTTP service (service.CoolingRequest)."""

    name: str
    unit: str
    meaning: str
    low: float
    low_inclusive: bool
    high: float
    high_inclusive: bool

    def allowed(self) -> str:
        lo = f"at least {self.low:g}" if self.low_inclusive else f"above {self.low:g}"
        hi = f"at most {self.high:g}" if self.high_inclusive else f"below {self.high:g}"
        return f"{lo} and {hi} {self.unit}"

    def contains(self, value: float) -> bool:
        above = value >= self.low if self.low_inclusive else value > self.low
        below = value <= self.high if self.high_inclusive else value < self.high
        return bool(above and below)

    def schema(self) -> dict[str, Any]:
        lo, hi = data.TRAIN_BOX[self.name]
        return {
            "unit": self.unit,
            "meaning": self.meaning,
            "allowed": {
                "min": self.low,
                "min_inclusive": self.low_inclusive,
                "max": self.high,
                "max_inclusive": self.high_inclusive,
            },
            "training_box": [lo, hi],
        }


PARAMS: dict[str, Param] = {
    p.name: p
    for p in (
        Param("melt_temp_c", "C", "melt temperature", physics.T_EJECT, False, 400.0, True),
        Param("mould_temp_c", "C", "mould wall temperature", 0.0, True, physics.T_EJECT, False),
        Param("thickness_mm", "mm", "wall thickness of the part", 0.0, False, 20.0, True),
        Param("diffusivity_mm2_s", "mm^2/s", "thermal diffusivity of the polymer", 0.0, False, 1.0, True),
        Param("htc_w_m2k", "W/(m^2 K)", "heat-transfer coefficient between part and mould", 0.0, False, 1e5, True),
        Param("latent_heat_kj_kg", "kJ/kg", "latent heat of crystallisation", 0.0, True, 300.0, True),
    )
}
assert tuple(PARAMS) == physics.PARAM_NAMES


def _param_field(name: str, required: bool = True) -> Any:
    p = PARAMS[name]
    lo, hi = data.TRAIN_BOX[name]
    bounds: dict[str, Any] = {("ge" if p.low_inclusive else "gt"): p.low, ("le" if p.high_inclusive else "lt"): p.high}
    text = (
        f"{p.meaning.capitalize()}, {p.unit}. Allowed: {p.allowed()}. "
        f"The surrogate was trained on {lo:g} to {hi:g}; outside that the solver answers."
    )
    default: Any = ... if required else None
    return Field(default, description=text, **bounds)


_STRICT = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ProcessInputs(BaseModel):
    """The six inputs of one cooling case."""

    model_config = _STRICT

    melt_temp_c: float = _param_field("melt_temp_c")
    mould_temp_c: float = _param_field("mould_temp_c")
    thickness_mm: float = _param_field("thickness_mm")
    diffusivity_mm2_s: float = _param_field("diffusivity_mm2_s")
    htc_w_m2k: float = _param_field("htc_w_m2k")
    latent_heat_kj_kg: float = _param_field("latent_heat_kj_kg")

    def as_array(self) -> np.ndarray[Any, Any]:
        values = (
            self.melt_temp_c,
            self.mould_temp_c,
            self.thickness_mm,
            self.diffusivity_mm2_s,
            self.htc_w_m2k,
            self.latent_heat_kj_kg,
        )
        return np.array([[float(value) for value in values]])

    def inputs(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in physics.PARAM_NAMES}


_PROFILE_FIELD = Field(
    False,
    description="Also return the temperature profiles: 12 output times by 33 positions from mid-plane to face.",
)
_OUT_OF_BOX_FIELD: Any = Field(
    "solver",
    description=(
        "What to do when an input is outside the training box: 'solver' answers with the solver "
        "(slower, reported in cost), 'refuse' returns a refusal and runs nothing."
    ),
)


class DescribeArgs(BaseModel):
    model_config = _STRICT


class SolverArgs(ProcessInputs):
    include_profile: bool = _PROFILE_FIELD


class PredictArgs(ProcessInputs):
    on_out_of_box: Literal["solver", "refuse"] = _OUT_OF_BOX_FIELD
    include_profile: bool = _PROFILE_FIELD


class CompareArgs(ProcessInputs):
    on_out_of_box: Literal["solver", "refuse"] = _OUT_OF_BOX_FIELD


class SweepArgs(BaseModel):
    """Five fixed inputs, one swept over an even grid. The swept input must be left out."""

    model_config = _STRICT

    parameter: Literal[physics.PARAM_NAMES] = Field(description="The input to sweep.")  # type: ignore[valid-type]
    start: float = Field(description="First value of the swept input, in its unit.")
    stop: float = Field(description="Last value of the swept input, in its unit.")
    points: int = Field(ge=2, le=MAX_SWEEP_POINTS, description=f"Number of grid points, 2 to {MAX_SWEEP_POINTS}.")
    on_out_of_box: Literal["solver", "refuse"] = _OUT_OF_BOX_FIELD
    melt_temp_c: float | None = _param_field("melt_temp_c", required=False)
    mould_temp_c: float | None = _param_field("mould_temp_c", required=False)
    thickness_mm: float | None = _param_field("thickness_mm", required=False)
    diffusivity_mm2_s: float | None = _param_field("diffusivity_mm2_s", required=False)
    htc_w_m2k: float | None = _param_field("htc_w_m2k", required=False)
    latent_heat_kj_kg: float | None = _param_field("latent_heat_kj_kg", required=False)

    @model_validator(mode="after")
    def _one_swept_five_fixed(self) -> SweepArgs:
        given = {n for n in physics.PARAM_NAMES if getattr(self, n) is not None}
        if self.parameter in given:
            raise ValueError(
                f"leave out {self.parameter}: it is the swept input, its values come from start, stop, points"
            )
        missing = [n for n in physics.PARAM_NAMES if n != self.parameter and n not in given]
        if missing:
            raise ValueError("give every input except the swept one; missing: " + ", ".join(missing))
        p = PARAMS[self.parameter]
        bad = [k for k in ("start", "stop") if not p.contains(getattr(self, k))]
        if bad:
            raise ValueError(f"{' and '.join(bad)} must be allowed values of {self.parameter}: {p.allowed()}")
        return self

    def grid(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        values = np.linspace(self.start, self.stop, self.points)
        params = np.empty((self.points, len(physics.PARAM_NAMES)))
        for j, name in enumerate(physics.PARAM_NAMES):
            params[:, j] = values if name == self.parameter else float(getattr(self, name))
        return values, params


class CheckArgs(BaseModel):
    model_config = _STRICT

    result_id: str = Field(
        pattern=r"^r-[0-9a-f]{16}$",
        description="The result_id of an earlier run_solver, predict_cooling or sweep_parameter answer.",
    )


class Refusal(Exception):
    def __init__(self, code: str, reason: str, hint: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.code, self.reason, self.hint, self.details = code, reason, hint, details

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "reason": self.reason, "hint": self.hint}
        if self.details:
            out["details"] = self.details
        return out


def _describe_error(err: Any, args_model: type[BaseModel]) -> str:
    loc = ".".join(str(part) for part in err["loc"]) or "arguments"
    name = str(err["loc"][0]) if err["loc"] else ""
    got = err.get("input")
    if not err["loc"]:
        return "arguments: " + str(err["msg"]).removeprefix("Value error, ")
    if err["type"] == "missing":
        text = f"{loc}: required"
    elif err["type"] == "extra_forbidden":
        allowed = ", ".join(args_model.model_fields)
        return f"{loc}: not an argument of this tool (arguments: {allowed})"
    else:
        shown = json.dumps(got, default=repr) if not isinstance(got, float) or math.isfinite(got) else repr(got)
        text = f"{loc}: {err['msg']} (got {shown[:80]})"
    if name in PARAMS:
        text += f"; allowed: {PARAMS[name].allowed()}"
    return text


def invalid_from_validation_error(exc: ValidationError, args_model: type[BaseModel]) -> Refusal:
    problems = [_describe_error(e, args_model) for e in exc.errors(include_url=False)]
    return Refusal(
        "invalid_input",
        "; ".join(problems),
        "Fix the arguments listed and call again. describe_model lists every input with its unit and limits.",
        {"problems": problems},
    )


@dataclass
class Cost:
    solver_runs: int = 0
    solver_ms: float = 0.0
    surrogate_evals: int = 0
    surrogate_ms: float = 0.0
    cache_hit: bool = False

    def as_dict(self, wall_ms: float) -> dict[str, Any]:
        return {
            "wall_ms": round(wall_ms, 3),
            "solver_runs": self.solver_runs,
            "solver_ms": round(self.solver_ms, 3),
            "surrogate_evals": self.surrogate_evals,
            "surrogate_ms": round(self.surrogate_ms, 3),
            "cache_hit": self.cache_hit,
        }
