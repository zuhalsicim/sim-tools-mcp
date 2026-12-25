# Changelog

All notable changes to `sim-tools-mcp` are recorded in this file.

## [Unreleased]

### Added
- Split `sim_tools_mcp/tools.py` into focused `<400`-line modules (`schemas.py`, `store.py`, `toolbox.py`, and backwards-compatible `tools.py` / `__init__.py` re-exports) with mirrored unit tests (`test_schemas.py`, `test_store.py`, `test_tools.py`, `test_examples.py`).
- Runnable examples (`examples/01_quickstart.py`, `examples/02_parameter_sweep.py`) and `scripts/check_spdx.py` executed in CI.
- `ARCHITECTURE.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `NOTICE`, `.typos.toml`, and `.github/pull_request_template.md`.

### Fixed
- `check_physics` takes its margins from `cooling_surrogate.checks.margins` and fails a stored answer with a non-finite profile or a cooling time that is not finite and positive, as `checks.run_all` does. A `worst` value that is not finite is reported as `null`.
- `describe_model` and every `result_id` now take the cooling-surrogate commit from `src/cooling_surrogate/UPSTREAM.json`, which the wheel now carries, instead of a typed commit that was not updated with the copied files. Every `result_id` changes, so the server computes answers again instead of returning ones stored under the old commit.

## [1.0.3] - 2026-12-08

### Fixed
- Isolated default stdio benchmark result stores per subprocess while preserving explicit `SIM_TOOLS_STORE` cross-process SQLite sharing and DB-ordered LRU eviction.
- Withheld surrogate numbers and error metrics in `compare_with_solver` whenever inputs fall outside the training box or fail a physics check.
- Pinned `MKL_NUM_THREADS=1` prior to loading PyTorch in benchmark and test runners for bit-exact parity on multi-vCPU Intel Xeon runners.

## [1.0.2] - 2026-12-03

### Added
- Initial PyPI and MCP Registry release of the six physics-gated cooling simulation tools, persistent content-addressed result store, and reproducible `bench/` measurement suite.
