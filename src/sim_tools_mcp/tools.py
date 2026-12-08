# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The tools an agent can call, as plain Python. `server.py` only puts them on MCP.

Every call returns one JSON object, an envelope:

    {"ok": true,  "tool": ..., "result_id": ..., "answer": {...}, "cost": {...}}
    {"ok": false, "tool": ..., "refusal": {"code": ..., "reason": ..., "hint": ...}, "cost": {...}}

`answer` and `refusal` depend only on the arguments and the model: the same call gives the same
bytes, in the same process or a new one. `cost` is measured on every call (wall time, solver runs,
surrogate evaluations, whether the answer came from the result store).

The physics, the surrogate and the checks are cooling-surrogate's code, unchanged (src/cooling_surrogate).
What this module adds is the part an agent needs: typed inputs with units and limits, refusals that say
what was wrong and what to do instead, the solver as automatic fallback outside the training box or
when an answer fails a physics check, and a store of the last 4,096 results so that a repeated call
costs nothing and a later process can check a result by its id.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cooling_surrogate import checks, data, metrics, model, monitor, physics

LIBRARY = {
    "name": "cooling-surrogate",
    "url": "https://github.com/zuhalsicim/cooling-surrogate",
    "commit": "58b7397387e59713452d75d85f2714ef157b1e4d",
}
BUNDLE_DIR = Path(__file__).parent / "model_v1"
MAX_SWEEP_POINTS = 101
STORE_SIZE = 4096

# A new process reads this file, so check_physics still knows an id after a restart.
_STORE_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS answers (
    result_id TEXT PRIMARY KEY,
    tool TEXT NOT NULL,
    answer TEXT NOT NULL,
    params BLOB NOT NULL,
    t_cool BLOB NOT NULL,
    field BLOB NOT NULL,
    heat BLOB NOT NULL,
    seen INTEGER NOT NULL
)
"""
_STORE_INDEX_DDL = "CREATE INDEX IF NOT EXISTS answers_seen_idx ON answers (seen)"


def default_store_path() -> Path:
    """File the server reopens so a new process can check_physics an earlier id."""
    chosen = os.environ.get("SIM_TOOLS_STORE")
    if chosen:
        return Path(chosen)
    return Path.home() / ".sim-tools-mcp" / "results.sqlite"


@dataclass(frozen=True)
class Param:
    """One process input. The limits are those of cooling-surrogate's HTTP service (service.CoolingRequest)."""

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
        # Named attributes, in PARAM_NAMES order (asserted where PARAMS is built).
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


def _invalid(exc: ValidationError, args_model: type[BaseModel]) -> Refusal:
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


@dataclass
class Outputs:
    """What check_physics needs of a stored answer: inputs and the returned outputs, per case."""

    params: np.ndarray[Any, Any]  # (B, 6)
    t_cool: np.ndarray[Any, Any]  # (B,)
    field: np.ndarray[Any, Any]  # (B, F, N)
    heat: np.ndarray[Any, Any]  # (B, F)


@dataclass
class Stored:
    tool: str
    answer: dict[str, Any]
    outputs: Outputs


def result_id(tool: str, args: BaseModel, model_info: dict[str, Any]) -> str:
    """Content address of an answer: tool, validated arguments, model weights, library commit."""
    key = {
        "tool": tool,
        "args": args.model_dump(mode="json"),
        "weights_sha256": model_info["weights_sha256"],
        "model_version": model_info["model_version"],
        "library_commit": LIBRARY["commit"],
    }
    blob = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
    return "r-" + hashlib.sha256(blob).hexdigest()[:16]


def _profile(thickness_mm: float, t_cool: float, field_c: np.ndarray[Any, Any]) -> dict[str, Any]:
    return {
        "positions_mm": np.linspace(0.0, thickness_mm / 2.0, model.N_NODES).tolist(),
        "times_s": (physics.FRACTIONS * t_cool).tolist(),
        "temperatures_c": field_c.tolist(),
        "layout": "temperatures_c[i][j]: time i, position j (0 is the mid-plane, the last is the face)",
    }


# Margins behind each physics check, in the check's own unit; a case violates a check when its
# value is above the limit. tests/test_tools.py checks that these give the same verdicts as checks.py.
CHECK_LIMITS = {
    "within_bounds": (checks.TOL_K, "K", "how far the answer goes below the mould or above the melt temperature"),
    "cools_monotonically": (checks.TOL_K, "K", "largest warming of any point between two output times"),
    "coolest_at_face": (checks.TOL_K, "K", "largest rise from mid-plane towards the mould face"),
    "energy_balance": (
        checks.TOL_ENERGY,
        "fraction",
        "mismatch of heat removed and drop in stored enthalpy, over the heat the wall can give off",
    ),
    "ejects_at_cooling_time": (
        checks.TOL_EJECT_K,
        "K",
        "distance of the mid-plane from the ejection temperature at the answered cooling time",
    ),
}


def check_values(out: Outputs) -> dict[str, np.ndarray[Any, Any]]:
    case = physics.Case.from_params(out.params)
    below_mould = case.t_mould - out.field.min(axis=(1, 2))
    above_melt = out.field.max(axis=(1, 2)) - case.t_melt
    start = case.half * physics.enthalpy(case.t_melt, case.latent)
    stored = physics.stored_heat(out.field, case, physics.N_CELLS)
    residual = np.abs(start[:, None] - stored - out.heat) / physics.removable_heat(case)[:, None]
    return {
        "within_bounds": np.maximum(below_mould, above_melt),
        "cools_monotonically": np.diff(out.field, axis=1).max(axis=(1, 2)),
        "coolest_at_face": (out.field - np.minimum.accumulate(out.field, axis=2)).max(axis=(1, 2)),
        "energy_balance": residual.max(axis=1),
        "ejects_at_cooling_time": np.abs(out.field[:, -1, 0] - physics.T_EJECT),
    }


def _array_bytes(array: np.ndarray[Any, Any]) -> bytes:
    buf = io.BytesIO()
    # allow_pickle is off: a replaced store file must not be able to run code when it is loaded.
    np.save(buf, np.ascontiguousarray(array), allow_pickle=False)
    return buf.getvalue()


def _array_from_bytes(blob: Any) -> np.ndarray[Any, Any]:
    array = np.load(io.BytesIO(bytes(blob)), allow_pickle=False)
    return cast(np.ndarray[Any, Any], array)


def _row_to_stored(row: tuple[Any, ...]) -> Stored:
    _rid, tool, answer, params, t_cool, field_blob, heat = row
    return Stored(
        str(tool),
        cast(dict[str, Any], json.loads(str(answer))),
        Outputs(
            _array_from_bytes(params),
            _array_from_bytes(t_cool),
            _array_from_bytes(field_blob),
            _array_from_bytes(heat),
        ),
    )


@contextmanager
def _store_transaction(path: Path) -> Iterator[sqlite3.Connection]:
    """One short write-locked transaction, then the file is free for the next process to open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    try:
        db.execute("PRAGMA busy_timeout = 30000")
        db.execute("PRAGMA journal_mode = TRUNCATE")
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_STORE_TABLE_DDL)
            db.execute(_STORE_INDEX_DDL)
            yield db
    finally:
        db.close()


def _next_seen(db: sqlite3.Connection) -> int:
    row = db.execute("SELECT COALESCE(MAX(seen), 0) FROM answers").fetchone()
    latest = int(row[0]) if row is not None else 0
    return max(time.time_ns(), latest + 1)


def _prune_db(db: sqlite3.Connection, max_entries: int) -> None:
    db.execute(
        """
        DELETE FROM answers
        WHERE result_id NOT IN (
            SELECT result_id FROM answers
            ORDER BY seen DESC, result_id DESC
            LIMIT ?
        )
        """,
        (max_entries,),
    )


def _load_store(path: Path, max_entries: int) -> OrderedDict[str, Stored]:
    loaded: OrderedDict[str, Stored] = OrderedDict()
    with _store_transaction(path) as db:
        _prune_db(db, max_entries)
        rows = db.execute(
            "SELECT result_id, tool, answer, params, t_cool, field, heat FROM answers ORDER BY seen ASC, result_id ASC"
        ).fetchall()
    for row in rows:
        loaded[str(row[0])] = _row_to_stored(row)
    return loaded


def _save_stored(path: Path, rid: str, item: Stored, max_entries: int) -> set[str]:
    payload = json.dumps(item.answer, separators=(",", ":"), allow_nan=False)
    with _store_transaction(path) as db:
        seen = _next_seen(db)
        db.execute(
            """
            INSERT INTO answers (result_id, tool, answer, params, t_cool, field, heat, seen)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(result_id) DO UPDATE SET
                tool = excluded.tool,
                answer = excluded.answer,
                params = excluded.params,
                t_cool = excluded.t_cool,
                field = excluded.field,
                heat = excluded.heat,
                seen = excluded.seen
            """,
            (
                rid,
                item.tool,
                payload,
                _array_bytes(item.outputs.params),
                _array_bytes(item.outputs.t_cool),
                _array_bytes(item.outputs.field),
                _array_bytes(item.outputs.heat),
                seen,
            ),
        )
        _prune_db(db, max_entries)
        return {str(row[0]) for row in db.execute("SELECT result_id FROM answers").fetchall()}


def _fetch_and_touch_stored(path: Path, rid: str, local: Stored | None) -> Stored | None:
    """Verify `rid` is in SQLite, advance its `seen` order, and load it if missing locally."""
    with _store_transaction(path) as db:
        if local is not None:
            exists = db.execute("SELECT 1 FROM answers WHERE result_id = ?", (rid,)).fetchone()
            if exists is None:
                return None
            db.execute("UPDATE answers SET seen = ? WHERE result_id = ?", (_next_seen(db), rid))
            return local
        row = db.execute(
            "SELECT result_id, tool, answer, params, t_cool, field, heat FROM answers WHERE result_id = ?",
            (rid,),
        ).fetchone()
        if row is None:
            return None
        db.execute("UPDATE answers SET seen = ? WHERE result_id = ?", (_next_seen(db), rid))
        return _row_to_stored(row)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str
    args: type[BaseModel]
    handler: Callable[..., tuple[dict[str, Any], Outputs | None]]
    stores: bool


@dataclass
class ToolBox:
    net: Any
    meta: model.ModelMeta
    info: dict[str, Any]
    store_path: Path | None = None
    store_size: int = STORE_SIZE
    _store: OrderedDict[str, Stored] = field(default_factory=OrderedDict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.lo, self.hi = np.asarray(self.meta.box_lo), np.asarray(self.meta.box_hi)
        if self.store_path is not None:
            self._store = _load_store(self.store_path, self.store_size)

    @classmethod
    def load(
        cls,
        bundle_dir: Path = BUNDLE_DIR,
        int8: bool = False,
        *,
        store_path: Path | None = None,
        store_size: int = STORE_SIZE,
    ) -> ToolBox:
        """Load the promoted model. Refuses weights whose SHA-256 is not the registered one.

        `int8` swaps in cooling-surrogate's int8 copy of the same weights, which its gate blocked
        for breaking physics; it exists here only to test that the guard catches such answers.
        `store_path` keeps the result store in that file so a later process can check its ids.
        """
        torch.set_num_threads(1)
        info = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
        digest = data.sha256_file(bundle_dir / "model" / "weights.pt")
        if digest != info["weights_sha256"]:
            raise RuntimeError(f"weights SHA-256 {digest} is not the registered {info['weights_sha256']}")
        net, meta = model.load(bundle_dir / "model")
        lo, hi = data.box_arrays(data.TRAIN_BOX)
        if not (np.allclose(meta.box_lo, lo) and np.allclose(meta.box_hi, hi)):
            raise RuntimeError("the model's training box is not the library's TRAIN_BOX")
        if int8:
            net = model.quantize_int8(net)
            info = {**info, "model_version": info["model_version"] + "-int8", "quantized": True}
        return cls(net=net, meta=meta, info=info, store_path=store_path, store_size=store_size)

    def call(self, tool: str, arguments: Any = None) -> dict[str, Any]:
        start = time.perf_counter()
        cost = Cost()
        try:
            spec = TOOLS.get(tool)
            if spec is None:
                raise Refusal("unknown_tool", f"no tool named {tool!r}", "Tools: " + ", ".join(TOOLS))
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise Refusal("invalid_input", "arguments must be a JSON object", "Send the arguments as an object.")
            try:
                args = spec.args.model_validate(arguments)
            except ValidationError as exc:
                raise _invalid(exc, spec.args) from None
            rid = result_id(tool, args, self.info) if spec.stores else None
            with self._lock:
                stored = self._lookup_stored(rid) if rid is not None else None
                if stored is not None:
                    answer, cost.cache_hit = stored.answer, True
                else:
                    answer, outputs = spec.handler(self, args, cost)
                    if rid is not None and outputs is not None:
                        self._put_stored(rid, Stored(tool, answer, outputs))
            envelope: dict[str, Any] = {"ok": True, "tool": tool, "result_id": rid, "answer": answer}
        except Refusal as refusal:
            envelope = {"ok": False, "tool": tool, "refusal": refusal.as_dict()}
        envelope["cost"] = cost.as_dict(1000.0 * (time.perf_counter() - start))
        return envelope

    def _solve(self, params: np.ndarray[Any, Any], cost: Cost) -> physics.Solution:
        start = time.perf_counter()
        try:
            sol = physics.solve(params)
        except RuntimeError as exc:
            raise Refusal(
                "solver_failed",
                f"the solver stopped: {exc}",
                "The wall cools too slowly to reach the ejection temperature within the solver's time limit; "
                "check the heat-transfer coefficient and the thickness.",
            ) from None
        finally:
            cost.solver_ms += 1000.0 * (time.perf_counter() - start)
        cost.solver_runs += int(params.shape[0])
        return sol

    def _surrogate(self, params: np.ndarray[Any, Any], cost: Cost) -> tuple[model.Prediction, list[list[str]]]:
        start = time.perf_counter()
        pred = model.predict(self.net, self.meta, params)
        verdicts = checks.run_all(pred, params)
        failed = [[name for name, bad in verdicts.items() if bad[i]] for i in range(params.shape[0])]
        cost.surrogate_ms += 1000.0 * (time.perf_counter() - start)
        cost.surrogate_evals += int(params.shape[0])
        return pred, failed

    def outside(self, params: np.ndarray[Any, Any]) -> list[list[str]]:
        res: list[list[str]] = monitor.out_of_box(params, self.lo, self.hi)
        return res

    def box(self) -> dict[str, list[float]]:
        return {name: [float(self.lo[i]), float(self.hi[i])] for i, name in enumerate(physics.PARAM_NAMES)}

    def _lookup_stored(self, rid: str) -> Stored | None:
        if self.store_path is None:
            item = self._store.get(rid)
            if item is not None:
                self._store.move_to_end(rid)
            return item
        local = self._store.get(rid)
        item = _fetch_and_touch_stored(self.store_path, rid, local)
        if item is None:
            self._store.pop(rid, None)
            return None
        self._store[rid] = item
        self._store.move_to_end(rid)
        while len(self._store) > self.store_size:
            self._store.popitem(last=False)
        return item

    def _put_stored(self, rid: str, item: Stored) -> None:
        if self.store_path is not None:
            live = _save_stored(self.store_path, rid, item, self.store_size)
            for old in [k for k in self._store if k not in live]:
                del self._store[old]
            self._store[rid] = item
            self._store.move_to_end(rid)
            return
        self._store[rid] = item
        self._store.move_to_end(rid)
        while len(self._store) > self.store_size:
            self._store.popitem(last=False)

    def stored(self, rid: str) -> Stored | None:
        return self._lookup_stored(rid)


def _describe(tb: ToolBox, _args: DescribeArgs, _cost: Cost) -> tuple[dict[str, Any], None]:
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


def _solver(tb: ToolBox, args: SolverArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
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


def _route(tb: ToolBox, params: np.ndarray[Any, Any], on_out_of_box: str, cost: Cost) -> dict[str, Any]:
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


def _predict(tb: ToolBox, args: PredictArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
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


def _sweep(tb: ToolBox, args: SweepArgs, cost: Cost) -> tuple[dict[str, Any], Outputs]:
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
    tb: ToolBox,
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


def _compare(tb: ToolBox, args: CompareArgs, cost: Cost) -> tuple[dict[str, Any], None]:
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


def _check(tb: ToolBox, args: CheckArgs, _cost: Cost) -> tuple[dict[str, Any], None]:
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
        report[name] = {
            "violated_cases": int(np.sum(v > limit)),
            "worst": float(v.max()),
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
