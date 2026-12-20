# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Physics checks on a prediction. Each returns a boolean per case: True means the case violates it.

The same checks run in the gate (over a test set) and in the service (on every answer, before it is
returned). They need no solver run, only the inputs and the predicted outputs.

A check is the margin from ``margins`` compared with that check's tolerance.
"""

from __future__ import annotations

import numpy as np

from . import physics
from .model import Prediction

TOL_K = 1.0  # temperature slack for bounds and monotonicity
TOL_ENERGY = 0.02  # energy balance slack, as a fraction of the heat the wall can give off
TOL_EJECT_K = 2.0  # mid-plane at the predicted cooling time vs the ejection temperature

LIMITS = {
    "within_bounds": TOL_K,
    "cools_monotonically": TOL_K,
    "coolest_at_face": TOL_K,
    "energy_balance": TOL_ENERGY,
    "ejects_at_cooling_time": TOL_EJECT_K,
}


def margins(pred: Prediction, case: physics.Case) -> dict[str, np.ndarray]:
    """How far each case sits past a physics limit, in that limit's own unit.

    A larger number is a worse case. Zero is exactly on the physical bound the tolerance
    is measured from.
    """
    below_mould = case.t_mould - pred.field.min(axis=(1, 2))
    above_melt = pred.field.max(axis=(1, 2)) - case.t_melt
    start = case.half * physics.enthalpy(case.t_melt, case.latent)
    stored = physics.stored_heat(pred.field, case, physics.N_CELLS)
    residual = np.abs(start[:, None] - stored - pred.heat) / physics.removable_heat(case)[:, None]
    valid_t_cool = np.isfinite(pred.t_cool) & (pred.t_cool > 0)
    eject_margin = np.where(valid_t_cool, np.abs(pred.field[:, -1, 0] - physics.T_EJECT), np.inf)
    return {
        "within_bounds": np.maximum(below_mould, above_melt),
        "cools_monotonically": np.diff(pred.field, axis=1).max(axis=(1, 2)),
        # Compare each node with the coolest point between it and the mid-plane.
        # This catches both a slow rise across the wall and a jump after an interior dip.
        "coolest_at_face": (pred.field - np.minimum.accumulate(pred.field, axis=2)).max(axis=(1, 2)),
        "energy_balance": residual.max(axis=1),
        "ejects_at_cooling_time": eject_margin,
    }


def _violates(values: dict[str, np.ndarray], name: str) -> np.ndarray:
    return np.asarray(~(values[name] <= LIMITS[name]), dtype=bool)


def within_bounds(pred: Prediction, case: physics.Case) -> np.ndarray:
    """Never colder than the mould or hotter than the melt."""
    return _violates(margins(pred, case), "within_bounds")


def cools_monotonically(pred: Prediction, case: physics.Case) -> np.ndarray:
    """No point warms up between two output times (the wall only loses heat)."""
    return _violates(margins(pred, case), "cools_monotonically")


def coolest_at_face(pred: Prediction, case: physics.Case) -> np.ndarray:
    """At every time the temperature falls from the mid-plane towards the mould face."""
    return _violates(margins(pred, case), "coolest_at_face")


def energy_balance(pred: Prediction, case: physics.Case) -> np.ndarray:
    """Heat that left through the face equals the drop in stored enthalpy of the predicted profile."""
    return _violates(margins(pred, case), "energy_balance")


def ejects_at_cooling_time(pred: Prediction, case: physics.Case) -> np.ndarray:
    """The predicted profile at the predicted cooling time has its mid-plane at the ejection temperature."""
    return _violates(margins(pred, case), "ejects_at_cooling_time")


CHECKS = {
    "within_bounds": within_bounds,
    "cools_monotonically": cools_monotonically,
    "coolest_at_face": coolest_at_face,
    "energy_balance": energy_balance,
    "ejects_at_cooling_time": ejects_at_cooling_time,
}


def run_all(pred: Prediction, params: np.ndarray) -> dict[str, np.ndarray]:
    case = physics.Case.from_params(params)
    values = margins(pred, case)
    return {name: _violates(values, name) for name in CHECKS}
