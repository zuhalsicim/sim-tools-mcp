# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Through the MCP client: correctness, safety and the agent session, in memory and over stdio."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from bench import correctness, latency, safety, session
from bench.agent import QUESTIONS, Agent, truth_mould_temp
from bench.clients import call, connect, stdio_params
from sim_tools_mcp.tools import default_store_path

pytestmark = pytest.mark.anyio


async def test_tool_answers_equal_direct_library_calls():
    async with connect("memory") as client:
        res = await correctness.run(client)
    assert res["mismatches"] == []
    assert res["checked"] == res["equal"] > 100
    assert res["sweep_vs_single_point_max_rel_diff"] < 1e-6


async def test_bad_calls_are_refused_or_routed_never_silently_answered():
    async with connect("memory") as client:
        bat = await safety.run_battery(client)
        fuzz = await safety.run_fuzz(client, 80)
        guard = await safety.run_guard(client, 8)
    bad = [r["label"] for r in bat["rows"] if not r["as_expected"]]
    assert bad == []
    assert bat["silent_surrogate_answers"] == 0 and fuzz["silent_surrogate_answers"] == 0
    assert bat["refusals"] == bat["refusals_with_reason_and_hint"] == bat["refusals_flagged_is_error"]
    assert fuzz["mismatches"] == []
    assert guard["returned_answers_failing_a_check"] == 0


async def test_with_a_broken_model_no_failing_answer_comes_back():
    async with connect("memory", int8=True) as client:
        guard = await safety.run_guard(client, 12)
    assert guard["surrogate_answers_failing_a_check"] > 0
    assert guard["answered_by"].get("solver:physics_check", 0) == guard["surrogate_answers_failing_a_check"]
    assert guard["returned_answers_failing_a_check"] == 0


@pytest.mark.parametrize("question", QUESTIONS, ids=[q.name for q in QUESTIONS])
async def test_scripted_agent_finds_the_crossing_and_confirms_it_with_the_solver(question):
    truth = truth_mould_temp(question)
    async with connect("memory") as client:
        agent = Agent(client)
        result = await agent.plan_sweep(question)
    assert -question.resolution_c < result["answer_c"] - truth <= 0
    assert result["solver_at_answer_s"] <= question.target_s < result["solver_at_next_s"]
    assert result["physics_checks_passed"]
    summary = agent.log.summary()
    assert summary["tool_calls"] <= 9 and summary["refusals"] == 0
    if question.name == "leaves_box":
        sweeps = [c for c in agent.log.calls if c["tool"] == "sweep_parameter"]
        assert all(c["sources"].get("solver", 0) > 0 for c in sweeps)


async def test_stdio_server_lists_tools_and_answers_like_in_memory():
    async with connect("stdio") as a, connect("memory") as b:
        tools = {t.name for t in (await a.list_tools()).tools}
        assert tools == {
            "describe_model",
            "run_solver",
            "predict_cooling",
            "sweep_parameter",
            "check_physics",
            "compare_with_solver",
        }
        ra = await call(a, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 44.0})
        rb = await call(b, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 44.0})
        assert ra.envelope["answer"] == rb.envelope["answer"] and ra.envelope["result_id"] == rb.envelope["result_id"]
        bad = await call(a, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 120.0})
        assert bad.is_error and bad.envelope["refusal"]["code"] == "invalid_input"


async def test_two_server_processes_give_byte_identical_answers():
    async with connect("stdio") as first, connect("stdio") as second:
        det = await correctness.determinism(first, second)
    assert det["same_in_second_process"] == det["same_when_repeated"] == det["calls"]
    assert det["repeats_served_from_store"] == det["calls"] and det["solver_runs_on_repeat"] == 0


async def test_session_runner_records_every_plan():
    res = await session.run(transport="memory", questions=QUESTIONS[:1])
    runs = {r["plan"]: r for r in res["questions"][0]["runs"]}
    assert set(runs) == {"sweep", "points", "solver"}
    assert all(r["within_resolution"] for r in runs.values())
    assert runs["sweep"]["tool_calls"] < runs["points"]["tool_calls"]


def test_stdio_params_gives_fresh_isolated_store_by_default():
    first = stdio_params()
    second = stdio_params()
    assert first.env is not None and second.env is not None
    p1 = Path(first.env["SIM_TOOLS_STORE"])
    p2 = Path(second.env["SIM_TOOLS_STORE"])
    try:
        assert p1 != p2
        assert p1 != default_store_path()
        assert p2 != default_store_path()
    finally:
        shutil.rmtree(p1.parent, ignore_errors=True)
        shutil.rmtree(p2.parent, ignore_errors=True)


async def test_benchmark_stdio_connections_are_isolated_while_explicit_store_persists(tmp_path):
    args = {**QUESTIONS[0].fixed, "mould_temp_c": 44.0}
    async with connect("stdio") as first:
        r1 = await call(first, "predict_cooling", args)
    async with connect("stdio") as second:
        r2 = await call(second, "predict_cooling", args)
    assert r1.envelope["cost"]["cache_hit"] is False
    assert r2.envelope["cost"]["cache_hit"] is False

    # Repeated latency benchmark runs must never time cached answers from an earlier run.
    for _ in range(2):
        res = await latency.run(fast=1, slow=1, warmup=1)
        by_name = {row["scenario"]: row for row in res["scenarios"]}
        assert by_name["predict_cooling, inside the box"]["cache_hits"] == 0
        assert by_name["run_solver"]["cache_hits"] == 0
        assert by_name["sweep_parameter, 41 points inside the box"]["cache_hits"] == 0
        cached = by_name["predict_cooling, same call again (result store)"]
        assert cached["cache_hits"] == cached["mcp"]["n"]

    # Explicit store_path still persists across stdio server restarts.
    shared = tmp_path / "shared.sqlite"
    async with connect("stdio", store_path=shared) as writer:
        rid = (await call(writer, "predict_cooling", args)).envelope["result_id"]
    async with connect("stdio", store_path=shared) as reader:
        checked = await call(reader, "check_physics", {"result_id": rid})
    assert checked.envelope["ok"] is True
    assert checked.envelope["answer"]["result_id"] == rid
    assert checked.envelope["answer"]["all_passed"] is True
