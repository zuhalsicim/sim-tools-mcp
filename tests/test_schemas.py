# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring sim_tools_mcp.schemas: strict parameter validation, SweepArgs, Cost, and Refusal."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bench.cases import BASE
from sim_tools_mcp.schemas import (
    MAX_SWEEP_POINTS,
    PARAMS,
    CheckArgs,
    Cost,
    PredictArgs,
    ProcessInputs,
    Refusal,
    SweepArgs,
    invalid_from_validation_error,
)
from sim_tools_mcp.server import tool_definitions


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


def test_integers_are_numbers_and_process_inputs_roundtrip(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "melt_temp_c": 230})
    assert env["ok"] and env["answer"]["inputs"]["melt_temp_c"] == 230.0
    parsed = ProcessInputs.model_validate(BASE)
    assert parsed.as_array().shape == (1, 6)
    assert parsed.inputs() == BASE


def test_sweep_args_and_check_args_validation():
    with pytest.raises(ValidationError) as exc_info:
        SweepArgs.model_validate({**BASE, "parameter": "mould_temp_c", "start": 20.0, "stop": 60.0, "points": 5})
    refusal = invalid_from_validation_error(exc_info.value, SweepArgs)
    assert isinstance(refusal, Refusal)
    assert refusal.code == "invalid_input"
    assert "leave out mould_temp_c" in refusal.reason

    fixed = {k: v for k, v in BASE.items() if k != "mould_temp_c"}
    valid = SweepArgs.model_validate(
        {**fixed, "parameter": "mould_temp_c", "start": 20.0, "stop": 60.0, "points": MAX_SWEEP_POINTS}
    )
    vals, grid = valid.grid()
    assert vals.shape == (MAX_SWEEP_POINTS,) and grid.shape == (MAX_SWEEP_POINTS, 6)

    with pytest.raises(ValidationError):
        CheckArgs.model_validate({"result_id": "bad-id"})
    assert CheckArgs.model_validate({"result_id": "r-0123456789abcdef"}).result_id == "r-0123456789abcdef"


def test_extra_fields_and_cost_formatting():
    with pytest.raises(ValidationError) as exc_info:
        PredictArgs.model_validate({**BASE, "unexpected_key": 1.0})
    refusal = invalid_from_validation_error(exc_info.value, PredictArgs)
    assert "not an argument of this tool" in refusal.reason
    cost_dict = Cost(solver_runs=1, solver_ms=12.3456, surrogate_evals=2, surrogate_ms=0.4567).as_dict(15.6789)
    assert cost_dict["wall_ms"] == 15.679 and cost_dict["solver_ms"] == 12.346
