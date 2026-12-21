# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Core cooling-surrogate runtime state: verified weights loading, solver/surrogate execution, and LRU/SQLite access."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cooling_surrogate import checks, data, model, monitor, physics

from .schemas import BUNDLE_DIR, Cost, Refusal
from .store import STORE_SIZE, Stored, fetch_and_touch_stored, load_store, save_stored


@dataclass
class EngineState:
    """Loaded surrogate network, training-box bounds, and bounded result store."""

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
            self._store = load_store(self.store_path, self.store_size)

    @classmethod
    def _load_bundle(
        cls, bundle_dir: Path = BUNDLE_DIR, int8: bool = False
    ) -> tuple[Any, model.ModelMeta, dict[str, Any]]:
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
        return net, meta, info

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
        item = fetch_and_touch_stored(self.store_path, rid, local)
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
            live = save_stored(self.store_path, rid, item, self.store_size)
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
