# Changelog

All notable changes to this project will be documented in this file.
The format is inspired by [Keep a Changelog](https://keepachangelog.com/); versioning follows semantic versioning.

## [Unreleased] — v0.7.1 (hardening: trust nothing that comes off disk)

### Fixed

- **Brain file integrity** — `load` now rejects files with unexpected size (trailing bytes) and sanity-checks every persisted double in the used regions (weights, biases, recurrent weights, state): non-finite (NaN/Inf) or absurd-magnitude values are refused before they can poison training. Previously a bit-flipped weight passed validation silently.
- **Strict `load_csv` column parsing** — `1junk` (any trailing garbage after the column count) is now rejected instead of silently read as `1`. The last unchecked `strtol` in the engine, closed.
- README roadmap renumbered (duplicate v0.7 entries → v0.7 + v0.8).

### Verified

- Local: NaN-flipped weight file → rejected; appended-bytes file → rejected; `1junk` → rejected; valid brain still loads.
- CI: new rejection test `invalid_csv_cols.anaf` + a corruption step that flips weight bytes (`dd`, offset 48) and appends garbage — both must be rejected.

## [Unreleased] — v0.7 (words on the web)

### Added

- **Web Q&A mode** — `export_web` auto-detects a loaded vocabulary (`load_vocab`) and exports a word-answering chat page: VOCAB + ANSWERS embedded, JS tokenizer (letters → ids → multi-hot), stateless forward pass, argmax answer with confidence, 30% floor → fallback, unknown-word hint. QA requires `layout="chat"` (enforced with a clear error).
- **`web/qa.anaf` → `docs/qa.html`** — emerald-themed Q&A page; Node-verified: capital → 99% monrovia, mountain → kilimanjaro, boiling point → honest fallback, unknown words → hint.
- **Numbers-chat letters hint** — the landing chat points to `qa.html` when a visitor types letters.
- **`js_escape()`** — answer texts pass strict JS-literal escaping (backslash, quotes, `\uXXXX` for `< > &`) plus runtime HTML escaping: no injection path from vocab files.
- **CI**: qa.html export gate (13 gates total).

### Changed

- Version banner 0.7; chat JS helpers (`escH`, `addMsg`) moved to the shared block emitted for all chat pages.

## [Unreleased] — v0.6 (words: Africa answers questions)

### Added

- **`load_vocab "<file>"`** — loads two-section word/answer tables (`[words]` + `[answers]`, contiguous ids, letters-only words, strict limits) into static engine tables.
- **`qa Africa`** — interactive word-level question answering: questions are tokenized into multi-hot bag-of-words vectors, a stateless forward pass scores every answer, the best is printed with its confidence; below a 30% confidence floor Africa prints the fallback answer (convention: last vocabulary entry) instead of guessing; zero-known-word questions get a canned hint.
- **Knowledge-base pipeline** — `tools/build_qa_dataset.ps1` compiles a curated Liberia/Africa KB (14 answers, 62 words, 49 training rows including all-zero fallback rows) into `africa/datasets/qa/africa_qa.vocab` + `africa_qa_train.csv` + held-out `africa_qa_test.txt`.
- **`africa/models/qa/qa.anaf`** — trains `[62 -> 48 -> 14]` to loss 0.000179, then enters Q&A mode.
- **`tools/test_qa.ps1`** — honest held-out evaluation: **10/10** unseen phrasings answered correctly, including the out-of-domain fallback case.
- **CI**: live QA gate asserting factual answers, the greeting, and the fallback.
- Limits: `MAX_CSV_COLS` raised 64 → 96 (wide multi-hot Q&A rows); new `MAX_ANSWERS` (16), `MAX_WORD_LEN` (24), `MAX_ANSWER_LEN` (160).

### Verified

- QA session: factual questions at 99% confidence; "boiling point of water" → honest fallback; unknown words → hint; held-out accuracy 10/10.
- Full regression suite green on the portable PRNG.

## [Unreleased] — v0.5 part 1b (web chat interface + design system + World Bank source)

### Added

- **Web chat interface** — `export_web ... layout="chat"`: bubble conversation UI where every visitor message runs a *stateful* forward pass in the browser. The recurrent weights (`w_hh`) are now exported alongside the feedforward ones, so Africa's memory genuinely carries across turns client-side (verified under Node: turn 2 differs from a stateless pass). "New session" resets memory.
- **Design system in the language** — four built-in themes (`midnight`, `daylight`, `emerald`, `sunset`; `dark`/`light` remain aliases), theme cycle toggle persisted via localStorage, `accent="#rrggbb"` custom color (strict hex validation), `layout="card|chat"`, gradient headline, soft shadows, motion, and responsive CSS down to phones.
- **World Bank data source** — `tools/fetch_data.ps1` now also fetches Liberia GDP growth + inflation (CC-BY 4.0, no key), normalizes, and documents in SOURCES.md: `liberia_indicators_norm.csv` (23 complete years) + `liberia_scaling_params.json`.

### Changed

- `docs/index.html` and `docs/iris.html` regenerated as chat pages (midnight / daylight themes).
- CI landing gate now asserts the chat UI, `forwardChat`, and the `const HH` export.

### Verified

- Chat memory under Node: turn 1 `[0,1]` → 0.9818; turn 2 `[1,1]` → 0.0192 vs stateless 0.0193 (memory changes the answer); HH 6×6 exported.
- Card layout regression intact (form, run(), theme alias dark→midnight, accent injection).
- New rejections verified: invalid theme, invalid accent, chat layout without hidden layer.
- World Bank fetch: 23 complete years (2002-2024), normalized; SOURCES.md regenerated with correct structure.

## [Unreleased] — v0.5 (part 1: conversation, web polish, first real-data pipeline)

### Added

- **`chat Africa`** — interactive stdin/stdout conversation loop: each typed line becomes a stateful forward pass; the recurrent state carries memory across turns; malformed input is reported without ending the session; ends on `quit`/`exit`/EOF.
- **export_web upgrades** — dark/light theme toggle (persisted via localStorage), `labels=` output labels, `input_labels=` input-field labels. Labels pass a strict whitelist (letters, digits, spaces, `. - ( ) / + % :`) — the only non-numeric strings that may reach generated JavaScript.
- **Iris demo page** — `web/iris.anaf` → `docs/iris.html`: light theme, species + measurement labels.
- **Dataset pipeline** — `tools/fetch_data.ps1` (zero-install PowerShell): fetches Open-Meteo archive data for Monrovia, Liberia (2024, CC-BY 4.0, no API key), drops incomplete rows, min-max normalizes to [0,1], writes raw + normalized + pairs CSVs, `scaling_params.json`, and regenerates `datasets/SOURCES.md` with URL/date/license.
- **Weather model** — `africa/models/weather/predict_temp.anaf`: next-day temperature from real Monrovia data; loss 0.0131 vs 0.0586 mean-prediction baseline (4.5× better).
- **Chat demo** — `africa/models/chat/demo.anaf` + `sine_sequence.csv`: stateful sequence learning (loss 0.0016) followed by an interactive conversation.
- **CI**: weather loss gate, piped-chat smoke test, Iris page export gate, theme-toggle assertion.

### Verified

- Chat session (piped): numeric responses, graceful recovery from malformed input, clean exit.
- Weather: 366/366 rows fetched and complete; model loss 0.0131 beats baseline 0.0586.
- Both web pages verified under Node: exact forward passes (XOR 0.98/0.02; Iris versicolor at 1.0000), labels present, toggle present.
- Full regression suite re-run: XOR, Iris, deep ReLU, 1M-step stream, landing export — all gates green on the portable PRNG.

## [Unreleased] — v0.4.1 (post-release portability fixes)

### Changed

- **Portable PRNG**: the engine now uses its own xorshift32 generator instead of libc `rand()` — weight initialization (and therefore training) is now identical on every platform. Found by CI: glibc's `rand()` stranded the deep-ReLU Iris model in a collapse basin that MinGW's `rand()` never hit.
- **Robust deep-ReLU model**: `iris_relu` resized to `[4 -> 16 -> 8 -> 3]`, lr 0.03, 10k epochs — converges to loss 0.0134 with all three test flowers at 1.0000 confidence on any platform.
- CI compile step links `-lm` (required on Linux; was missing — the first CI run caught it).
- Docs: all verified-output numbers refreshed; determinism sections rewritten (SPEC §6, ARCHITECTURE §7).

### Verified

- Full suite re-run locally on the portable PRNG: XOR (loss 0.000262), Iris sigmoid (0.0141), Iris deep ReLU (0.0134; 1.0000 × 3 flowers), stream learn (55,794 steps, EMA 0.0149 vs 0.0840 baseline), landing-page export.

## [v0.4.0] — 2026-12-30 — first public release (includes v0.1 through v0.4)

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

### Added (v0.3)

- **Multi-hidden-layer networks** — `init Africa [4 -> 8 -> 4 -> 3]` (up to 4 hidden layers, 64 neurons per layer).
- **Selectable activations** — `sigmoid` (default), `relu`, `tanh` for hidden layers; output layer always sigmoid.
- **Recurrent (Elman) state** — `stateful` train/predict options, `reset Africa` command, truncated BPTT through time for recurrent gradients.
- **`stream Africa "<file>" [steps=N] [lr=F] [learn]`** — disk streaming through the fixed-size state in O(1) RAM; default cap 1,000,000 steps; `learn` mode trains next-step prediction.
- **`speak <var> max=N`** — language-level output budget.
- **Versioned brain files** — magic header `ANAF` + format version 3; old v0.1/v0.2 brains rejected with an explicit migration message.
- **Models** — `africa/models/iris_relu` (deep ReLU Iris) and `africa/models/context/stream_demo` (1M-step streaming).
- **Tests & CI** — `invalid_activation.anaf` rejection test; `speak max=1` in the stress test; CI gates for the deep ReLU model and the streaming loss (must beat the 0.0840 uniform-byte baseline).
- **Docs** — SPEC and ARCHITECTURE rewritten for v0.3 (multi-layer math, BPTT, honest streaming section).

### Changed (v0.3)

- Weight initialization: fan-in-scaled (Xavier/He) with zero biases (was: uniform ±1). `MAX_TENSOR` raised to 4096; new limits `MAX_DIM` 64, `MAX_TRANS` 5.
- Brain file format is versioned — **v0.1/v0.2 brains are incompatible** (retrain and re-save).

### Verified (v0.3)

- Deep ReLU Iris `[4 -> 8 -> 4 -> 3]` (lr 0.05): loss 0.0177; all three test flowers at 1.0000 confidence.
- XOR and sigmoid-Iris models re-verified on the rewritten engine: loss 0.000251 and 0.0139; all CI grep patterns still match.
- Streaming learn on `lang/src/anaf.c`: 39,860 steps, EMA loss 0.0151 vs 0.0840 uniform-byte baseline.
- Streaming 1,000,000 steps from a 2.1 MB file: 2.3 s, state fixed at 32 doubles (O(1) RAM confirmed).
- Dying-ReLU documented: lr 0.2 collapses the deep relu net on unnormalized Iris (loss frozen at 0.3276); lr 0.05 converges.

### Added (v0.4)

- **`export_web` command** — bakes Africa's trained weights into a single self-contained HTML page with a live in-browser playground (generated JavaScript forward pass; no server, no dependencies). All script-supplied strings are HTML-escaped; only numbers reach the generated JavaScript.
- **Landing page** — `web/landing.anaf` trains Africa on XOR and exports `docs/index.html` (4.6 KB). Verified with Node: the embedded JS reproduces the XOR truth table (0.0103 / 0.9844 / 0.9816 / 0.0235).
- **Comment rule fix** — `//` inside double-quoted strings is now a literal, so URLs (`https://...`) survive inside quoted option values.
- **Tests & CI** — `invalid_export.anaf` rejection test; landing-page export gate.

### Changed (v0.4)

- Interpreter version banner 0.4; `export_web` options are strict (unknown options/values rejected with line numbers).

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
