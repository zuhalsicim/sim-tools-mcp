# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring sim_tools_mcp.store: content-addressed result_id, bounded LRU/SQLite store, and check_values."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bench.cases import BASE, fixed_cases
from cooling_surrogate import checks, model, physics
from sim_tools_mcp.store import CHECK_LIMITS, Outputs, check_values, default_store_path
from sim_tools_mcp.tools import BUNDLE_DIR, ToolBox


def test_same_call_twice_same_answer_from_the_store():
    tb = ToolBox.load()
    first = tb.call("run_solver", BASE)
    second = tb.call("run_solver", dict(reversed(list(BASE.items()))))
    assert first["result_id"] == second["result_id"] and first["answer"] == second["answer"]
    assert second["cost"]["cache_hit"] and second["cost"]["solver_runs"] == 0
    assert len(tb._store) == 1


def test_result_ids_depend_on_arguments_and_model():
    tb, tb8 = ToolBox.load(), ToolBox.load(int8=True)
    a = tb.call("predict_cooling", BASE)["result_id"]
    assert a == ToolBox.load().call("predict_cooling", BASE)["result_id"]
    assert a != tb.call("predict_cooling", {**BASE, "include_profile": True})["result_id"]
    assert a != tb.call("run_solver", BASE)["result_id"]
    assert a != tb8.call("predict_cooling", BASE)["result_id"]


def test_store_is_bounded_and_forgets_oldest(tmp_path):
    path = tmp_path / "results.sqlite"
    tb = ToolBox.load(store_path=path)
    tb.store_size = 3
    ids = [tb.call("predict_cooling", {**BASE, "mould_temp_c": 30.0 + i})["result_id"] for i in range(5)]
    assert list(tb._store) == ids[2:]
    assert tb.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"
    again = ToolBox.load(store_path=path)
    assert list(again._store) == ids[2:]
    assert again.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"


def test_in_memory_store_is_bounded_and_forgets_oldest():
    tb = ToolBox.load(store_size=3)
    ids = [tb.call("predict_cooling", {**BASE, "mould_temp_c": 30.0 + i})["result_id"] for i in range(5)]
    assert list(tb._store) == ids[2:]
    assert tb.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"


def test_shared_store_two_processes_evict_by_db_seen_order_and_respect_cap(tmp_path):
    path = tmp_path / "shared.sqlite"
    server_a = ToolBox.load(store_path=path, store_size=3)
    cases = [{**BASE, "mould_temp_c": 30.0 + i} for i in range(7)]
    ids = [server_a.call("predict_cooling", cases[i])["result_id"] for i in range(3)]
    server_b = ToolBox.load(store_path=path, store_size=3)

    touch_script = (
        "import json, sys; from pathlib import Path; from sim_tools_mcp.tools import ToolBox; "
        "tb = ToolBox.load(store_path=Path(sys.argv[1]), store_size=3); "
        "env = tb.call('predict_cooling', json.loads(sys.argv[2])); "
        "assert env['cost']['cache_hit'] is True, env"
    )
    subprocess.run(
        [sys.executable, "-c", touch_script, str(path), json.dumps(cases[0])],
        check=True,
    )

    id3 = server_a.call("predict_cooling", cases[3])["result_id"]
    with sqlite3.connect(path) as db:
        rows = [row[0] for row in db.execute("SELECT result_id FROM answers ORDER BY seen ASC").fetchall()]
    assert rows == [ids[2], ids[0], id3]

    assert server_b.call("check_physics", {"result_id": ids[1]})["refusal"]["code"] == "unknown_result_id"
    assert server_b.call("check_physics", {"result_id": ids[0]})["ok"] is True
    assert server_b.call("check_physics", {"result_id": id3})["ok"] is True

    id4 = server_b.call("predict_cooling", cases[4])["result_id"]
    id5 = server_a.call("predict_cooling", cases[5])["result_id"]
    id6 = server_b.call("predict_cooling", cases[6])["result_id"]
    with sqlite3.connect(path) as db:
        rows = [row[0] for row in db.execute("SELECT result_id FROM answers ORDER BY seen ASC").fetchall()]
    assert rows == [id4, id5, id6]
    restarted = ToolBox.load(store_path=path, store_size=3)
    assert list(restarted._store) == [id4, id5, id6]


def test_second_store_from_the_same_path_checks_the_written_id(tmp_path):
    path = tmp_path / "results.sqlite"
    first = ToolBox.load(store_path=path)
    rid = first.call("predict_cooling", BASE)["result_id"]
    assert first.call("predict_cooling", BASE)["cost"]["cache_hit"] is True
    second = ToolBox.load(store_path=path)
    checked = second.call("check_physics", {"result_id": rid})
    assert checked["ok"] is True
    assert checked["answer"]["result_id"] == rid
    assert checked["answer"]["tool"] == "predict_cooling"
    assert checked["answer"]["all_passed"] is True


def test_default_store_path(monkeypatch, tmp_path):
    monkeypatch.setenv("SIM_TOOLS_STORE", str(tmp_path / "chosen.sqlite"))
    assert default_store_path() == tmp_path / "chosen.sqlite"
    monkeypatch.setenv("SIM_TOOLS_STORE", "")
    assert default_store_path() == Path.home() / ".sim-tools-mcp" / "results.sqlite"


def test_check_margins_give_the_same_verdicts_as_the_library(toolbox):
    params = np.array([[c["args"][n] for n in physics.PARAM_NAMES] for c in fixed_cases()])
    net8, meta = model.load(BUNDLE_DIR / "model")
    outputs: list[Any] = [
        physics.solve(params),
        model.predict(toolbox.net, toolbox.meta, params),
        model.predict(model.quantize_int8(net8), meta, params),
    ]
    violations = 0
    for out in outputs:
        values = check_values(Outputs(params, out.t_cool, out.field, out.heat))
        verdicts = checks.run_all(out, params)
        for name, (limit, _, _) in CHECK_LIMITS.items():
            assert np.array_equal(values[name] > limit, verdicts[name]), name
            violations += int(verdicts[name].sum())
    assert violations > 0


def test_coolest_at_face_catches_rises_above_and_below_midplane():
    n_t = len(physics.FRACTIONS)
    n_x = model.N_NODES
    params = np.array([[230.0, 50.0, 3.0, 0.1, 1000.0, 100.0]], dtype=np.float64)
    case = physics.Case.from_params(params)
    gradual = np.linspace(100.0, 120.0, n_x, dtype=np.float64)
    dip_then_rise = np.full(n_x, 50.0, dtype=np.float64)
    dip_then_rise[0] = 100.0
    dip_then_rise[-1] = 60.0

    for profile, expected_rise in ((gradual, 20.0), (dip_then_rise, 10.0)):
        field = np.broadcast_to(profile, (1, n_t, n_x)).copy()
        t_cool = np.array([10.0], dtype=np.float64)
        heat = np.zeros((1, n_t), dtype=np.float64)
        pred = model.Prediction(t_cool=t_cool, field=field, heat=heat)
        out = Outputs(params=params, t_cool=t_cool, field=field, heat=heat)
        assert bool(checks.coolest_at_face(pred, case)[0]) is True
        vals = check_values(out)
        assert float(vals["coolest_at_face"][0]) == pytest.approx(expected_rise, abs=1e-9)


@pytest.mark.parametrize(("name", "value"), [("field", np.nan), ("t_cool", np.nan), ("t_cool", 0.0), ("t_cool", -1.0)])
def test_check_physics_fails_a_stored_answer_the_gate_would_fail(name, value):
    tb = ToolBox.load()
    rid = tb.call("run_solver", BASE)["result_id"]
    out = tb._store[rid].outputs
    getattr(out, name)[...] = value
    verdicts = checks.run_all(model.Prediction(out.t_cool, out.field, out.heat), out.params)
    violated = {check: int(bad.sum()) for check, bad in verdicts.items()}
    assert violated["ejects_at_cooling_time"] == 1

    envelope = tb.call("check_physics", {"result_id": rid})
    report = envelope["answer"]["checks"]
    assert envelope["answer"]["all_passed"] is False
    assert {check: c["violated_cases"] for check, c in report.items()} == violated
    # Here every violated check has a non-finite margin; the server sends strict JSON, so it reads null.
    assert {check for check, c in report.items() if c["worst"] is None} == {check for check, n in violated.items() if n}
    json.dumps(envelope, allow_nan=False)
