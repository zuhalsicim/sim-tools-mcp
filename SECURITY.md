# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately through [GitHub Security Advisories](https://github.com/zuhalsicim/sim-tools-mcp/security/advisories/new) rather than opening a public issue.

Include the tool call payload or configuration, observed behavior, and expected behavior.

## Security Controls Built Into `sim-tools-mcp`

- **Registered weights digest check:** `ToolBox.load()` verifies `weights.pt` against its pinned SHA-256 in `bundle.json` before loading PyTorch weights.
- **No `pickle` deserialization in the result store:** Cached arrays in `~/.sim-tools-mcp/results.sqlite` are written and read exclusively with `allow_pickle=False`.
- **Strict input validation:** Every tool schema enforces `strict=True`, `extra="forbid"`, and `allow_inf_nan=False`, rejecting type coercion, `NaN`/`Inf`, and unknown fields before running solver or surrogate code.
- **CI supply-chain checks:** Every workflow pins GitHub Actions by full commit SHA with `persist-credentials: false`, audited by `zizmor`, `gitleaks`, CodeQL, `dependency-review-action`, and weekly `pip-audit`.

## Response Timeline & Supported Versions

Reports are reviewed within 7 days. Security fixes apply to the latest `1.0.x` release and `main`.
