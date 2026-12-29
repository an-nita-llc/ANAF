# Changelog

All notable changes to this project will be documented in this file.
The format is inspired by [Keep a Changelog](https://keepachangelog.com/); versioning follows semantic versioning.

## [v0.1.0] — 2026-12-29

### Added

- **annita_africa language v0.1** (`lang/`): single-file C interpreter (`lang/src/anaf.c`), zero dependencies, static arena memory with strict bounds checking.
  - Commands: `init`, `data`, `let`, `train`, `predict`, `speak`, `save`, `load`
  - Formal language specification (`lang/docs/SPEC.md`)
  - Safety tests: multi-row tensor stress test and malformed-script rejection tests (`lang/tests/`)
- **Africa neural engine v0.1** (`africa/`): two-layer MLP (sigmoid) with real backpropagation, deterministic weight seeding, and binary brain persistence.
  - XOR training pipeline and cross-process persistence verification (`africa/models/xor/`)
  - Architecture & mathematics documentation (`africa/docs/ARCHITECTURE.md`)
- **CI**: GitHub Actions workflow that compiles with `-Wall -Wextra`, gates on XOR convergence and brain persistence, and verifies that malformed scripts are rejected safely.
- Governance: `README.md`, `CONTRIBUTING.md`, `LICENSE` (GPLv3), `.gitignore`.

### Verified

- Africa learns XOR from random weights: loss 0.25 → 0.000188 in 10,000 epochs (lr 0.5); final predictions 0.01 / 0.98 / 0.99 / 0.01.
- Trained brain (~12 KB) reloads and answers correctly in a fresh process.
- Interpreter compiles clean with `-Wall -Wextra` (zero warnings).
