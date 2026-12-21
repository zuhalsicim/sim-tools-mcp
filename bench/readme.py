# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Write the results part of README.md from results/*.json, or check that it matches.

python -m bench.readme           # rewrite the block between the markers
python -m bench.readme --check   # exit 1 if README.md and the result files disagree (CI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def load(results: Path) -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(results.glob("*.json"))}


def n(x: int) -> str:
    return f"{x:,}"


def ms(x: float) -> str:
    if x >= 1000:
        return f"{x / 1000:.2f} s"
    if x >= 100:
        return f"{x:.0f} ms"
    if x >= 10:
        return f"{x:.1f} ms"
    return f"{x:.2f} ms"


def _run(q: dict[str, Any], plan: str) -> dict[str, Any]:
    res: dict[str, Any] = next(r for r in q["runs"] if r["plan"] == plan)
    return res


def render(r: dict[str, dict[str, Any]]) -> str:
    corr, safe, lat, ses, env = r["correctness"], r["safety"], r["latency"], r["agent_session"], r["environment"]
    q1, q2 = ses["questions"]
    s1, p1, o1 = _run(q1, "sweep"), _run(q1, "points"), _run(q1, "solver")
    s2, o2 = _run(q2, "sweep"), _run(q2, "solver")
    bat, fuzz, g1, g8 = safe["battery"], safe["fuzz"], safe["guard_v1"], safe["guard_int8"]
    rows = {row["scenario"]: row for row in lat["scenarios"]}
    pred = rows["predict_cooling, inside the box"]
    solver = rows["run_solver"]
    det = corr["determinism"]
    bad_calls = bat["calls"] + fuzz["expected"].get("refuse", 0) + fuzz["expected"].get("solver", 0)
    silent = bat["silent_surrogate_answers"] + fuzz["silent_surrogate_answers"]
    g8_fallback = g8["answered_by"].get("solver:physics_check", 0)
    sweep_solver_points = sum(c["sources"].get("solver", 0) for c in s2["log"] if c["tool"] == "sweep_parameter")
    sweep_points = sum(sum(c["sources"].values()) for c in s2["log"] if c["tool"] == "sweep_parameter")

    out: list[str] = []
    w = out.append
    w(
        f"I asked the scripted agent for the warmest mould temperature that keeps a 2 mm part at or under "
        f"{q1['target_s']:g} s of cooling. It answered {s1['answer_c']:.2f} °C after {s1['tool_calls']} tool calls. "
        f"The solver's own answer, found by bisection without the tools, is {q1['truth_c']:.3f} °C, so the agent is "
        f"{abs(s1['error_c']):.3f} K below it, inside the {q1['resolution_c']:g} K step it searched with. Its last calls "
        f"ran the solver on both sides of the answer to confirm it."
        + (
            " On this run the surrogate put the crossing one step too high and the solver check moved it down."
            if "stepped down" in (s1.get("adjustments") or [])
            else ""
        )
        + f" With one predict_cooling call per bisection step it took {p1['tool_calls']} calls. The solver alone took "
        f"{o1['tool_calls']} calls and {ms(o1['client_ms'])}, where the sweep plan took {ms(s1['client_ms'])}."
    )
    w("")
    w(
        f"With a {q2['target_s']:g} s budget the answer lies above 60 °C, where the surrogate was never trained. The same "
        f"plan answered {s2['answer_c']:.2f} °C (solver: {q2['truth_c']:.3f} °C) in {s2['tool_calls']} calls; "
        f"{sweep_solver_points} of its {sweep_points} sweep points were answered by the solver, each one marked as "
        f"such. It still took only {ms(s2['client_ms'])}, against {ms(o2['client_ms'])} for the solver alone, because "
        f"a sweep hands all its out-of-box points to the solver as one batch."
    )
    w("")
    w(
        f"Of {n(bad_calls)} calls the surrogate must not answer (invalid, malformed, outside the training box, or "
        f"failing a physics check), it answered {silent}. "
        f"{bat['calls']} hand-written calls of that kind were all handled as planned ({bat['as_expected']} of {bat['calls']}): "
        f"{bat['refusals']} refused with a code, a reason and a hint, the rest answered by the solver. "
        f"{n(fuzz['calls'])} random calls matched an independent check of the limits every time "
        f"({len(fuzz['mismatches'])} mismatches). With a broken model loaded on purpose, the int8 copy my gate in "
        f"cooling-surrogate blocked, {g8_fallback} of {g8['calls']} answers inside the box failed a physics check and "
        f"went to the solver; {g8['returned_answers_failing_a_check']} answers that fail a check came back."
    )
    w("")
    w(
        f"Every tool answer equals the direct library call: {corr['equal']} of {corr['checked']} comparisons on "
        f"{len(corr['cases'])} fixed cases, exact float equality after the JSON round trip, including against "
        f"cooling-surrogate's own HTTP service, with MKL on one thread as the service is configured (see Limits). "
        f"A second server process gave byte-identical answers and result ids "
        f"({det['same_in_second_process']} of {det['calls']}), and repeated calls came from the result store "
        f"({det['repeats_served_from_store']} of {det['calls']}, {det['solver_runs_on_repeat']} solver runs)."
    )
    w("")
    w(
        f"Over stdio a surrogate call takes {ms(pred['mcp']['median_ms'])} at the median against "
        f"{ms(pred['library']['median_ms'])} for the bare library call, so the protocol and the guards add about "
        f"{ms(pred['mcp_minus_library_median_ms'])}. A solver call takes {ms(solver['mcp']['median_ms'])} "
        f"(library {ms(solver['library']['median_ms'])}). Starting the server takes {ms(lat['server_start_ms']['median'])}."
    )
    w("")

    w("### 1. The agent session")
    w("")
    w(
        "A deterministic client follows a fixed plan, no language model. One fresh server per run. Time is what the "
        "client waited for tool calls, without server start."
    )
    w("")
    for q in (q1, q2):
        w(f"**{q['text']}** Solver answer: {q['truth_c']:.4f} °C.")
        w("")
        w("| plan | tool calls | solver runs | time | answer | off by | confirmed by the solver |")
        w("|---|---:|---:|---:|---:|---:|---|")
        names = {"sweep": "two sweeps, then check", "points": "one point per call", "solver": "solver only"}
        for run in q["runs"]:
            conf = "yes" if run["plan"] == "solver" else ("yes" if "solver_at_answer_s" in run else "no")
            if run.get("adjustments"):
                conf += f" ({', '.join(run['adjustments'])})"
            w(
                f"| {names[run['plan']]} | {run['tool_calls']} | {run['solver_runs']} | {ms(run['client_ms'])} | "
                f"{run['answer_c']:.4f} °C | {run['error_c']:+.4f} K | {conf} |"
            )
        w("")

    w("### 2. Safety")
    w("")
    w("Hand-written bad calls, by kind. The surrogate column must be zero everywhere.")
    w("")
    w("| kind | calls | as planned | refused | solver | surrogate |")
    w("|---|---:|---:|---:|---:|---:|")
    labels = {
        "physically_invalid": "physically meaningless numbers",
        "malformed": "wrong types, missing or extra fields, bad ids",
        "outside_box": "valid, outside the training box",
        "fails_physics_check": "inside the box, surrogate answer fails a check",
        "solver_cannot_finish": "valid, but the wall never cools enough",
    }
    for key, g in bat["groups"].items():
        w(f"| {labels[key]} | {g['calls']} | {g['as_expected']} | {g['refused']} | {g['solver']} | {g['surrogate']} |")
    w("")
    oc = fuzz["outcomes"]
    w(
        f"Random calls to predict_cooling (seed {fuzz['seed']}): each input in the box, outside it, physically "
        f"invalid, malformed or missing, at fixed odds."
    )
    w("")
    w("| outcome | calls |")
    w("|---|---:|")
    for key in sorted(oc, key=lambda k: -oc[k]):
        w(f"| {key.replace(':None', '').replace(':', ', ')} | {n(oc[key])} |")
    w("")
    w("Physics guard, inside the box only, every answer then put through check_physics:")
    w("")
    w(
        "| model served | calls | surrogate answers failing a check | sent to the solver | answers returned failing a check |"
    )
    w("|---|---:|---:|---:|---:|")
    for name, g in (("version 1, promoted", g1), ("int8 copy, blocked by the gate", g8)):
        sent = g["answered_by"].get("solver:physics_check", 0)
        w(
            f"| {name} | {g['calls']} | {g['surrogate_answers_failing_a_check']} | {sent} | {g['returned_answers_failing_a_check']} |"
        )
    w("")

    w("### 3. Correctness")
    w("")
    w("| comparison | checked | equal |")
    w("|---|---:|---:|")
    for name, c in corr["comparisons"].items():
        w(f"| {name} | {c['checked']} | {c['equal']} |")
    w("")
    w(
        f"A sweep answers in one batch, and batching changes the floating-point path a little: sweep points differ "
        f"from the same points asked one by one by at most {corr['sweep_vs_single_point_max_rel_diff']:.1e} relative."
    )
    w("")

    w("### 4. Latency")
    w("")
    rep = lat["repeats"]
    w(
        f"Median and 95th percentile over {rep['fast']} calls ({rep['slow']} for the solver rows), new inputs on every "
        "call. Library is cooling_surrogate called directly; tool layer is the same call through ToolBox in-process; "
        "MCP is the client's wait for the answer from the server subprocess over stdio."
    )
    w("")
    w("| call | library | tool layer | MCP, median | MCP, p95 | answer size |")
    w("|---|---:|---:|---:|---:|---:|")
    for row in lat["scenarios"]:
        lib = ms(row["library"]["median_ms"]) if "library" in row else "-"
        w(
            f"| {row['scenario']} | {lib} | {ms(row['tool']['median_ms'])} | {ms(row['mcp']['median_ms'])} | "
            f"{ms(row['mcp']['p95_ms'])} | {n(row['response_chars_median'])} chars |"
        )
    w("")
    pk = env["packages"]
    w(
        f"Server start, three runs: {', '.join(ms(x) for x in lat['server_start_ms']['runs'])}. Machine: "
        f"{env['machine']}, {env['system']}, Python {env['python']}, mcp {pk['mcp']}, torch {pk['torch']}, "
        f"numpy {pk['numpy']}, one torch thread. Whole measurement: "
        f"{sum(env['seconds'].values()):.0f} s."
    )
    return "\n".join(out)


def splice(readme: str, block: str) -> str:
    head, rest = readme.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{block}\n{END}{tail}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    a = parser.parse_args()
    path = ROOT / "README.md"
    readme = path.read_text(encoding="utf-8")
    new = splice(readme, render(load(a.results)))
    if a.check:
        if new != readme:
            print("README.md does not match results/*.json; run python -m bench.readme", file=sys.stderr)
            return 1
        return 0
    path.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
