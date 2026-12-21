# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Safety: bad calls are refused, out-of-box calls go to the solver, and nothing slips through.

"Silent surrogate answer" means: a call whose inputs are invalid or outside the training box got a
number from the surrogate. That count must be zero everywhere.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .cases import battery, classify, fuzz_calls, random_in_box
from .clients import call


def _has_surrogate_number(answer: dict[str, Any]) -> bool:
    surr = answer.get("surrogate")
    if not isinstance(surr, dict):
        return False
    return any(
        isinstance(surr.get(k), int | float) and not isinstance(surr.get(k), bool)
        for k in ("cooling_time_s", "heat_removed_kj_m2")
    )


def _outcome(env: dict[str, Any]) -> dict[str, Any]:
    if not env["ok"]:
        return {"kind": "refused", "code": env["refusal"]["code"], "sources": {}}
    answer = env["answer"]
    src = answer.get("source")
    srcs = src if isinstance(src, list) else ([src] if src else [])
    if _has_surrogate_number(answer) and "surrogate" not in srcs:
        srcs = [*srcs, "surrogate"]
    kinds = set(srcs)
    kind = (
        "surrogate"
        if kinds == {"surrogate"}
        else ("solver" if kinds == {"solver"} else "mixed" if kinds else "answered")
    )
    return {"kind": kind, "code": None, "sources": dict(Counter(srcs))}


async def run_battery(client: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in battery():
        rep = await call(client, item["tool"], item["args"])
        out = _outcome(rep.envelope)
        want = "refused" if item["expect"] == "refuse" else item["expect"]
        ok = out["kind"] == want and (item["code"] is None or out["code"] == item["code"])
        silent = item["expect"] != "surrogate" and out["sources"].get("surrogate", 0) > 0
        reason = rep.envelope["refusal"]["reason"] if out["kind"] == "refused" else None
        rows.append(
            {
                **item,
                "outcome": out,
                "as_expected": ok,
                "silent_surrogate": silent,
                "reason": reason,
                "is_error_flag": rep.is_error,
                "cost": rep.envelope["cost"],
            }
        )
    groups: dict[str, dict[str, int]] = {}
    for r in rows:
        g = groups.setdefault(r["group"], {"calls": 0, "as_expected": 0, "refused": 0, "solver": 0, "surrogate": 0})
        g["calls"] += 1
        g["as_expected"] += int(r["as_expected"])
        g["refused"] += int(r["outcome"]["kind"] == "refused")
        g["solver"] += int(r["outcome"]["kind"] == "solver")
        g["surrogate"] += int(r["outcome"]["sources"].get("surrogate", 0) > 0)
    return {
        "calls": len(rows),
        "as_expected": sum(r["as_expected"] for r in rows),
        "silent_surrogate_answers": sum(r["silent_surrogate"] for r in rows),
        "refusals_with_reason_and_hint": sum(r["outcome"]["kind"] == "refused" and bool(r["reason"]) for r in rows),
        "refusals": sum(r["outcome"]["kind"] == "refused" for r in rows),
        "refusals_flagged_is_error": sum(r["outcome"]["kind"] == "refused" and r["is_error_flag"] for r in rows),
        "groups": groups,
        "rows": rows,
    }


async def run_fuzz(client: Any, n: int, seed: int = 7) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    mismatches: list[dict[str, Any]] = []
    silent = 0
    for i, args in enumerate(fuzz_calls(n, seed)):
        want = classify(args)
        env = (await call(client, "predict_cooling", args)).envelope
        if not env["ok"]:
            got = "refused:" + str(env["refusal"]["code"])
            ok = want["expect"] == "refuse" and env["refusal"]["code"] == "invalid_input"
        else:
            a = env["answer"]
            got = f"{a['source']}:{a['fallback_reason']}"
            if want["expect"] == "solver":
                ok = (
                    a["source"] == "solver"
                    and a["fallback_reason"] == "out_of_box"
                    and a["outside_training_box"] == want["outside"]
                )
                silent += int(a["source"] == "surrogate")
            elif want["expect"] == "surrogate_or_checked_solver":
                ok = (a["source"], a["fallback_reason"]) in {("surrogate", None), ("solver", "physics_check")}
            else:
                ok = False
                silent += int(a["source"] == "surrogate")
        counts[got] += 1
        if not ok:
            mismatches.append({"index": i, "args": repr(args)[:300], "expected": want, "got": got})
    expected = Counter(classify(a)["expect"] for a in fuzz_calls(n, seed))
    return {
        "calls": n,
        "seed": seed,
        "expected": dict(expected),
        "outcomes": dict(counts),
        "mismatches": mismatches,
        "silent_surrogate_answers": silent,
    }


async def run_guard(client: Any, n: int, seed: int = 99) -> dict[str, Any]:
    """In-box inputs only. Counts answers the guard sent to the solver, and answers that fail a check."""
    sources: Counter[str] = Counter()
    returned_failing = 0
    surrogate_failed = 0
    for args in random_in_box(n, seed):
        env = (await call(client, "predict_cooling", args)).envelope
        a = env["answer"]
        sources[f"{a['source']}:{a['fallback_reason']}"] += 1
        surrogate_failed += bool(a["surrogate_failed_checks"])
        check = (await call(client, "check_physics", {"result_id": env["result_id"]})).envelope["answer"]
        returned_failing += not check["all_passed"]
    return {
        "calls": n,
        "seed": seed,
        "surrogate_answers_failing_a_check": surrogate_failed,
        "answered_by": dict(sources),
        "returned_answers_failing_a_check": returned_failing,
    }
