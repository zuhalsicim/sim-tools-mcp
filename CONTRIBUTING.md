# Working on this repository

How to set up `sim-tools-mcp`, run every check, and make a change. Architectural module boundaries live in [ARCHITECTURE.md](ARCHITECTURE.md); design decisions and rejected alternatives live in [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12+
pip install -r requirements-dev.txt && pip install -e . --no-deps
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit

python scripts/check_spdx.py                         # 2-line Apache-2.0 SPDX headers
python examples/01_quickstart.py                     # runnable examples
python examples/02_parameter_sweep.py
pytest -q
coverage run -m pytest -q && coverage report         # >= 95% branch coverage, as in CI
mypy                                                 # strict static type checks
vulture                                              # dead-code check
lint-imports                                         # module boundary contracts
python -m bench.readme --check                       # README results match results/
pre-commit run --all-files                           # ruff, typos, actionlint, zizmor, gitleaks
```

## Layout

- `src/sim_tools_mcp/`: focused `<400`-line modules (`schemas.py`, `store.py`, `toolbox.py`, `tools.py`, `server.py`); `model_v1/` is version 1 of cooling-surrogate's promoted model.
- `src/cooling_surrogate/`: an unchanged byte-for-byte copy of nine Python files of cooling-surrogate and its `LICENSE`, verified against `UPSTREAM.json`. Never edit it here.
- `examples/`: standalone runnable scripts executed in CI.
- `scripts/check_spdx.py`: enforces the 2-line SPDX header across all non-vendored Python files.
- `bench/` and `results/`: reproducible correctness, safety, latency, and agent-session measurements.
- `tests/`: 1:1 test suite mirroring `schemas`, `store`, `toolbox`/`tools`, `server` (`test_mcp.py`), `examples`, `results`, and `vendored`.

## Rules for every change

- Every number inside `<!-- results:begin --> ... <!-- results:end -->` in `README.md` comes from `results/` via `python -m bench.readme`. Never edit those numbers by hand.
- `src/cooling_surrogate/` is verified byte-for-byte against `UPSTREAM.json` and a fresh upstream clone in CI. Never modify files inside `src/cooling_surrogate/`.
- Keep every Python module under 400 lines with zero dead code and the 2-line Apache-2.0 SPDX header at the top.
- Record any new dependency, tool, limit, or threshold in `DECISIONS.md` along with the rejected alternative.
