# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Quickstart: physics-gated surrogate prediction, automatic solver fallback, and result-id audit."""

from __future__ import annotations

from sim_tools_mcp import ToolBox


def main() -> None:
    tb = ToolBox.load()

    in_box_case = {
        "melt_temp_c": 230.0,
        "mould_temp_c": 40.0,
        "thickness_mm": 2.0,
        "diffusivity_mm2_s": 0.10,
        "htc_w_m2k": 2500.0,
        "latent_heat_kj_kg": 80.0,
    }
    fast = tb.call("predict_cooling", in_box_case)
    assert fast["ok"] is True
    assert fast["answer"]["source"] == "surrogate"

    checked = tb.call("check_physics", {"result_id": fast["result_id"]})
    assert checked["ok"] is True and checked["answer"]["all_passed"] is True

    # Thickness 4.5 mm lies outside the [1.0, 4.0] mm training box, so the finite-volume solver answers.
    out_of_box = tb.call("predict_cooling", {**in_box_case, "thickness_mm": 4.5})
    assert out_of_box["ok"] is True
    assert out_of_box["answer"]["source"] == "solver"
    assert out_of_box["answer"]["fallback_reason"] == "out_of_box"

    out_ans = out_of_box["answer"]
    print(f"In-box surrogate cooling time: {fast['answer']['cooling_time_s']:.3f} s ({fast['result_id']})")
    print(f"Physics checks passed:         {checked['answer']['all_passed']}")
    print(f"Out-of-box solver fallback:    {out_ans['cooling_time_s']:.3f} s (source={out_ans['source']})")


if __name__ == "__main__":
    main()
