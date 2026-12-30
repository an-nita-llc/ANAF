# Changelog

All notable changes to this project will be documented in this file.
The format is inspired by [Keep a Changelog](https://keepachangelog.com/); versioning follows semantic versioning.

## [Unreleased] — v0.2 (on `dev/lang`)

### Added

- **`load_csv` command** (`lang/src/anaf.c`): load plain numeric CSV datasets into flat-packed input/target tensors.
  - Automatic header detection, blank-line skipping, strict per-field validation
  - Column-count consistency checks, max 64 columns per row, static tensor limit enforcement
  - Errors report both the script line and the offending CSV line
- **Iris classification example** (`africa/models/iris/train.anaf`): Africa trains on the real Fisher Iris dataset (150 samples, 4 measurements, 3 one-hot-encoded species) — dominant-class confidence ≥ 0.998 on test flowers.
- **Datasets** (`africa/datasets/`): `iris.csv` (raw, with species label) and `iris_onehot.csv` (encoded targets, ready for `load_csv`).
- **CSV rejection test** (`lang/tests/invalid_csv.anaf` + `bad_data.csv`), enforced in CI.
- **CI**: Iris convergence gate added alongside the XOR gate.
- Interpreter version banner bumped to 0.2 on `dev/lang`.

### Verified

- Iris run: loss converges to 0.0148 (5000 epochs, lr 0.1); test-flower predictions `[0.9956, 0.0059, 0.0000]`, `[0.0044, 0.9999, 0.0000]`, `[0.0002, 0.0028, 0.9986]`.
- Malformed CSV rejected with script line + CSV line numbers, exit code 1.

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
