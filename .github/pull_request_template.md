## Summary

- What mechanism, tool behavior, or safeguard does this change modify?
- How was it verified?

## Checklist

- [ ] `python scripts/check_spdx.py` passes (and `src/cooling_surrogate/` remains byte-for-byte untouched)
- [ ] `pre-commit run --all-files` passes
- [ ] `mypy`, `vulture`, and `lint-imports` pass
- [ ] `coverage run -m pytest -q` (>= 95% branch coverage) and `examples/*.py` pass
- [ ] `python -m bench.readme --check` passes
