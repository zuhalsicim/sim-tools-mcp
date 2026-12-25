# Architecture

`sim-tools-mcp` exposes a fast neural thermal surrogate paired with a Crank-Nicolson finite-volume reference solver over the Model Context Protocol (MCP) so tool-calling agents never receive an out-of-distribution or physics-violating surrogate prediction.

## Subsystem Overview

```mermaid
flowchart LR
  AGENT["MCP Client / Agent<br/>stdio JSON-RPC"] --> SRV["sim_tools_mcp/server.py<br/>Low-level MCP Server"]
  SRV --> TOOLS["sim_tools_mcp/tools.py<br/>Public Python Facade"]
  TOOLS --> TB["sim_tools_mcp/toolbox.py<br/>ToolBox Dispatcher"]
  TB --> HND["sim_tools_mcp/handlers.py<br/>6 Physics-Gated Tool Handlers"]
  HND --> ENG["sim_tools_mcp/engine.py<br/>Verified Weights & EngineState"]
  ENG --> SCH["sim_tools_mcp/schemas.py<br/>Strict Unit-Typed Pydantic Schemas & Refusal"]
  ENG --> ST["sim_tools_mcp/store.py<br/>Content-Addressed LRU + SQLite Store"]
  ENG --> CS["cooling_surrogate (vendored)<br/>PyTorch Surrogate, 5 Physics Checks & FV Solver"]
```

## Module Responsibilities

| Path | Lines | Responsibility |
| :--- | ---: | :--- |
| `src/sim_tools_mcp/schemas.py` | <260 | Unit-suffixed parameter bounds (`Param`, `PARAMS`), strict Pydantic v2 input models (`strict=True`, `extra="forbid"`, `allow_inf_nan=False`), `Cost`, and actionable `Refusal` envelopes (`code`, `reason`, `hint`). |
| `src/sim_tools_mcp/store.py` | <245 | Deterministic content-addressed `result_id` (`r-<16 hex>`), the five physics check limits and margins (`CHECK_LIMITS`, `check_values`), and the bounded 4,096-entry in-memory + SQLite store (`allow_pickle=False`). |
| `src/sim_tools_mcp/engine.py` | <130 | `EngineState` verified PyTorch bundle loading (SHA-256 weights check), finite-volume solver invocation, surrogate check evaluation, and thread-safe store lookups. |
| `src/sim_tools_mcp/handlers.py` | <340 | `ToolSpec`, two-gate `_route` fallback, batched out-of-box solver sweeps, and the six tool handlers (`describe_model`, `run_solver`, `predict_cooling`, `sweep_parameter`, `check_physics`, `compare_with_solver`). |
| `src/sim_tools_mcp/toolbox.py` | <75 | `ToolBox` entrypoint validating JSON arguments and dispatching cached or live tool envelopes. |
| `src/sim_tools_mcp/tools.py` | <65 | Backwards-compatible public Python re-exports for direct library callers and benchmark harnesses. |
| `src/sim_tools_mcp/server.py` | <170 | Low-level `mcp.server.Server` wiring over `stdio`, stripping redundant Pydantic `title` keys to save prompt tokens and mapping `Refusal` envelopes to `CallToolResult(is_error=True)`. |
| `src/cooling_surrogate/` | Vendored | Unmodified byte-for-byte copy of `cooling-surrogate` verified against `UPSTREAM.json` SHA-256 hashes in `tests/test_vendored.py` and CI job `upstream`. |
| `bench/` | 10 files | Reproducible correctness, safety (`694` adversarial/out-of-box calls + quantized `int8` injection), stdio latency, scripted-agent bisection/sweep sessions, and `README.md` table renderer. |

## Key Invariants

1. **Zero untrusted surrogate numbers:** `_route` checks `monitor.out_of_box` and `checks.run_all` (`within_bounds`, `cools_monotonically`, `coolest_at_face`, `energy_balance`, `ejects_at_cooling_time`) before returning any prediction; failing cases fall back to `physics.solve` (or refuse when `on_out_of_box="refuse"`), and `compare_with_solver` sets `surrogate: null` whenever fallback triggers.
2. **Transport independence (`import-linter`):** `schemas`, `store`, `toolbox`, and `tools` never import `mcp`, so teams can call `ToolBox.load()` directly in Python services or tests without starting an MCP transport.
3. **Registered model provenance:** `ToolBox.load()` verifies the SHA-256 digest of `model_v1/model/weights.pt` against `bundle.json` at startup and refuses to serve altered weights.
4. **Safe persistence:** Stored NumPy arrays serialize via `np.save(..., allow_pickle=False)` inside short `BEGIN IMMEDIATE` SQLite transactions so multi-process MCP sessions share `result_id` lookups without pickle code-execution risk.

## Extending to Another Solver and Surrogate

1. **Define physical parameters and training-box bounds:** Add `Param` entries in `schemas.py` with explicit unit suffixes (`_mm`, `_c`, `_s`, `_pa`) and strict physical vs training-box intervals.
2. **Register domain conservation checks:** Add residual functions in `store.py` (`CHECK_LIMITS` and `check_values`) returning per-case violation magnitudes in physical units and count a case as violated unless `margin <= limit`, as the gate does, so NaN fails the check.
3. **Wire the solver fallback in `toolbox.py`:** Route out-of-box and check-failing rows as a single batched slice `params[rows]` to your reference solver so grid sweeps amortize solver startup overhead.
4. **Add adversarial cases:** Extend `bench/cases.py` and `tests/test_schemas.py` / `tests/test_tools.py` so `bench.safety` verifies zero silent surrogate leaks across valid, out-of-box, malformed, and degraded-checkpoint inputs.
