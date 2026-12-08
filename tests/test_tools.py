# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The tool layer on its own: inputs, refusals, routing, the store, the checks."""

from __future__ import annotations

import json
import math
import shutil
from typing import Any

import numpy as np
import pytest

from bench.cases import BASE, PHYSICS_CHECK_CASE, fixed_cases
from bench.safety import _outcome
from cooling_surrogate import checks, model, physics
from sim_tools_mcp.server import tool_definitions
from sim_tools_mcp.tools import BUNDLE_DIR, CHECK_LIMITS, PARAMS, TOOLS, Outputs, ToolBox, check_values


def test_every_input_in_every_schema_has_unit_range_and_box():
    for tool in tool_definitions():
        props = tool.input_schema["properties"]
        assert tool.input_schema["additionalProperties"] is False
        for name, p in PARAMS.items():
            if name not in props:
                continue
            node = props[name]
            node = next((o for o in node.get("anyOf", [node]) if o.get("type") == "number"), node)
            text = props[name]["description"]
            assert p.unit in text and "Allowed" in text and "trained on" in text, (tool.name, name)
            assert {"minimum", "exclusiveMinimum"} & set(node) and {"maximum", "exclusiveMaximum"} & set(node)


def test_tools_are_marked_read_only_and_idempotent():
    for tool in tool_definitions():
        annotations, schema = tool.annotations, tool.output_schema
        assert annotations is not None and schema is not None, tool.name
        assert annotations.read_only_hint and annotations.idempotent_hint
        assert not annotations.destructive_hint and not annotations.open_world_hint
        assert schema["required"] == ["ok", "tool", "cost"]


@pytest.mark.parametrize(
    "bad",
    ["230", True, None, [230.0], float("nan"), float("inf"), -float("inf")],
)
def test_wrong_types_and_non_finite_numbers_are_refused(toolbox, bad):
    env = toolbox.call("predict_cooling", {**BASE, "melt_temp_c": bad})
    assert env["ok"] is False and env["refusal"]["code"] == "invalid_input"
    assert "melt_temp_c" in env["refusal"]["reason"] and "allowed" in env["refusal"]["reason"]
    assert env["cost"]["surrogate_evals"] == env["cost"]["solver_runs"] == 0


def test_integers_are_numbers(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "melt_temp_c": 230})
    assert env["ok"] and env["answer"]["inputs"]["melt_temp_c"] == 230.0


def test_refuse_mode_runs_nothing_outside_the_box(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "thickness_mm": 4.5, "on_out_of_box": "refuse"})
    assert env["refusal"]["code"] == "outside_training_box"
    assert env["cost"]["surrogate_evals"] == env["cost"]["solver_runs"] == 0


def test_outside_the_box_the_solver_answers(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "thickness_mm": 4.5})
    a = env["answer"]
    assert (a["source"], a["fallback_reason"], a["outside_training_box"]) == ("solver", "out_of_box", ["thickness_mm"])
    want = physics.solve(np.array([[BASE[n] if n != "thickness_mm" else 4.5 for n in physics.PARAM_NAMES]]))
    assert a["cooling_time_s"] == float(want.t_cool[0])
    assert env["cost"]["solver_runs"] == 1


def test_inside_the_box_a_failed_check_sends_the_case_to_the_solver(toolbox):
    a = toolbox.call("predict_cooling", PHYSICS_CHECK_CASE)["answer"]
    assert a["source"] == "solver" and a["fallback_reason"] == "physics_check"
    assert a["surrogate_failed_checks"] == ["coolest_at_face"] and a["outside_training_box"] == []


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


def test_store_is_bounded_and_forgets_oldest():
    tb = ToolBox.load()
    tb.store_size = 3
    ids = [tb.call("predict_cooling", {**BASE, "mould_temp_c": 30.0 + i})["result_id"] for i in range(5)]
    assert list(tb._store) == ids[2:]
    assert tb.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"


def test_check_margins_give_the_same_verdicts_as_the_library(toolbox):
    """check_physics reports values; a value above its limit must be exactly a violation in checks.py."""
    params = np.array([[c["args"][n] for n in physics.PARAM_NAMES] for c in fixed_cases()])
    net8, meta = model.load(BUNDLE_DIR / "model")
    outputs: list[Any] = [
        physics.solve(params),
        model.predict(toolbox.net, toolbox.meta, params),
        model.predict(model.quantize_int8(net8), meta, params),  # fails often: both sides get exercised
    ]
    violations = 0
    for out in outputs:
        values = check_values(Outputs(params, out.t_cool, out.field, out.heat))
        verdicts = checks.run_all(out, params)
        for name, (limit, _, _) in CHECK_LIMITS.items():
            assert np.array_equal(values[name] > limit, verdicts[name]), name
            violations += int(verdicts[name].sum())
    assert violations > 0


def test_weights_with_another_hash_are_refused(tmp_path):
    shutil.copytree(BUNDLE_DIR, tmp_path / "b")
    w = tmp_path / "b" / "model" / "weights.pt"
    blob = bytearray(w.read_bytes())
    blob[-1] ^= 1
    w.write_bytes(bytes(blob))
    with pytest.raises(RuntimeError, match="SHA-256"):
        ToolBox.load(tmp_path / "b")


def test_every_envelope_is_plain_json(toolbox):
    for name in TOOLS:
        env = toolbox.call(name, {})
        json.dumps(env, allow_nan=False)
    env = toolbox.call("predict_cooling", {**BASE, "include_profile": True})
    text = json.dumps(env, allow_nan=False)
    assert all(math.isfinite(v) for row in env["answer"]["profile"]["temperatures_c"] for v in row)
    assert len(text) > 4000


def test_sweep_needs_the_swept_input_left_out(toolbox):
    args = {**BASE, "parameter": "mould_temp_c", "start": 20.0, "stop": 60.0, "points": 5}
    env = toolbox.call("sweep_parameter", args)
    assert env["refusal"]["code"] == "invalid_input" and "leave out mould_temp_c" in env["refusal"]["reason"]
    del args["mould_temp_c"]
    a = toolbox.call("sweep_parameter", args)["answer"]
    assert a["values"] == [20.0, 30.0, 40.0, 50.0, 60.0] and a["counts"] == {"surrogate": 5, "solver": 0}


def test_compare_with_solver_withholds_untrusted_surrogate_numbers(toolbox):
    in_box = toolbox.call("compare_with_solver", BASE)
    assert in_box["ok"]
    a_in = in_box["answer"]
    assert a_in["source"] == "solver"
    assert a_in["fallback_reason"] is None
    assert a_in["predict_cooling_would_use"] == "surrogate"
    assert a_in["surrogate"]["cooling_time_s"] > 0
    assert a_in["surrogate_error"]["cooling_time_rel"] >= 0

    outside = toolbox.call("compare_with_solver", {**BASE, "thickness_mm": 4.5})
    assert outside["ok"]
    a_out = outside["answer"]
    assert a_out["source"] == "solver"
    assert a_out["fallback_reason"] == "out_of_box"
    assert a_out["outside_training_box"] == ["thickness_mm"]
    assert a_out["predict_cooling_would_use"] == "solver"
    assert a_out["surrogate"] is None
    assert a_out["surrogate_error"] is None
    assert a_out["solver"]["cooling_time_s"] > 0
    assert outside["cost"]["surrogate_evals"] == 0
    assert outside["cost"]["solver_runs"] == 1
    assert _outcome(outside) == {"kind": "solver", "code": None, "sources": {"solver": 1}}

    refused = toolbox.call("compare_with_solver", {**BASE, "thickness_mm": 4.5, "on_out_of_box": "refuse"})
    assert refused["ok"] is False
    assert refused["refusal"]["code"] == "outside_training_box"
    assert refused["cost"]["surrogate_evals"] == refused["cost"]["solver_runs"] == 0

    failed = toolbox.call("compare_with_solver", PHYSICS_CHECK_CASE)
    assert failed["ok"]
    a_fail = failed["answer"]
    assert a_fail["source"] == "solver"
    assert a_fail["fallback_reason"] == "physics_check"
    assert a_fail["surrogate_failed_checks"] == ["coolest_at_face"]
    assert a_fail["predict_cooling_would_use"] == "solver"
    assert a_fail["surrogate"] is None
    assert a_fail["surrogate_error"] is None
    assert a_fail["solver"]["cooling_time_s"] > 0
    assert _outcome(failed) == {"kind": "solver", "code": None, "sources": {"solver": 1}}


def test_safety_outcome_flags_surrogate_numbers_in_compare_answers():
    leaked_no_source = {
        "ok": True,
        "answer": {
            "solver": {"cooling_time_s": 10.0, "heat_removed_kj_m2": 100.0},
            "surrogate": {"cooling_time_s": 12.5, "heat_removed_kj_m2": 95.0, "failed_checks": ["coolest_at_face"]},
        },
    }
    out_no_source = _outcome(leaked_no_source)
    assert out_no_source["sources"].get("surrogate", 0) == 1
    assert out_no_source["kind"] == "surrogate"

    leaked_with_solver_source = {
        "ok": True,
        "answer": {
            "source": "solver",
            "solver": {"cooling_time_s": 10.0, "heat_removed_kj_m2": 100.0},
            "surrogate": {"cooling_time_s": 12.5, "heat_removed_kj_m2": 95.0, "failed_checks": []},
        },
    }
    out_with_solver = _outcome(leaked_with_solver_source)
    assert out_with_solver["sources"].get("surrogate", 0) == 1
    assert out_with_solver["kind"] == "mixed"
