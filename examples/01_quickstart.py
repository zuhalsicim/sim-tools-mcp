# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Parameter sweep: single-call grid crossing the surrogate training-box boundary."""

from __future__ import annotations

from sim_tools_mcp import ToolBox


def main() -> None:
    tb = ToolBox.load()
    info = tb.call("describe_model")
    assert info["ok"] is True

    sweep = tb.call(
        "sweep_parameter",
        {
            "parameter": "mould_temp_c",
            "start": 40.0,
            "stop": 70.0,
            "points": 7,
            "melt_temp_c": 230.0,
            "thickness_mm": 2.0,
            "diffusivity_mm2_s": 0.10,
            "htc_w_m2k": 2500.0,
            "latent_heat_kj_kg": 80.0,
        },
    )
    assert sweep["ok"] is True
    counts = sweep["answer"]["counts"]
    # 40, 45, 50, 55, 60 C are inside [20, 60] C; 65, 70 C route to one batched solver call.
    assert counts == {"surrogate": 5, "solver": 2}
    print(f"Model {info['answer']['model']['version']} swept 7 points: {counts}")


if __name__ == "__main__":
    main()
