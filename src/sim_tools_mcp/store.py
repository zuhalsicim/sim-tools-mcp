# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed result store (in-memory LRU and SQLite) and physics-check residual metrics."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel

from cooling_surrogate import checks, physics

from .schemas import LIBRARY

STORE_SIZE = 4096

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


def load_store(path: Path, max_entries: int) -> OrderedDict[str, Stored]:
    loaded: OrderedDict[str, Stored] = OrderedDict()
    with _store_transaction(path) as db:
        _prune_db(db, max_entries)
        rows = db.execute(
            "SELECT result_id, tool, answer, params, t_cool, field, heat FROM answers ORDER BY seen ASC, result_id ASC"
        ).fetchall()
    for row in rows:
        loaded[str(row[0])] = _row_to_stored(row)
    return loaded


def save_stored(path: Path, rid: str, item: Stored, max_entries: int) -> set[str]:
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


def fetch_and_touch_stored(path: Path, rid: str, local: Stored | None) -> Stored | None:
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
