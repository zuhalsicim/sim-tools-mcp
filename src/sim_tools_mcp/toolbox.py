# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""ToolBox entrypoint combining verified model loading, strict validation, and cached tool dispatch."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .engine import EngineState
from .handlers import TOOLS, ToolSpec
from .schemas import BUNDLE_DIR, Cost, Refusal, invalid_from_validation_error
from .store import STORE_SIZE, Stored, result_id


@dataclass
class ToolBox(EngineState):
    """Plain-Python dispatcher for all six verified cooling simulation tools."""

    @classmethod
    def load(
        cls,
        bundle_dir: Path = BUNDLE_DIR,
        int8: bool = False,
        *,
        store_path: Path | None = None,
        store_size: int = STORE_SIZE,
    ) -> ToolBox:
        """Load the promoted model. Refuses weights whose SHA-256 is not the registered one."""
        net, meta, info = cls._load_bundle(bundle_dir=bundle_dir, int8=int8)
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
                raise invalid_from_validation_error(exc, spec.args) from None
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


__all__ = ["TOOLS", "ToolBox", "ToolSpec"]
