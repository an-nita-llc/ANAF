# annita-africa

**An ultra-lightweight, AI-native programming language and standalone neural engine, built from scratch in C — zero dependencies, zero GPUs, zero cloud.**

![CI](https://github.com/an-nita-llc/anaf/actions/workflows/ci.yml/badge.svg)

This monorepo hosts two tightly-coupled but cleanly separated projects under strict folder boundaries:

| Folder      | Project                       | Contents                                                                  |
| :---------- | :---------------------------- | :------------------------------------------------------------------------ |
| [`lang/`](lang/)   | **annita_africa language** | The `.anaf` interpreter (single-file C), language specification, safety tests |
| [`africa/`](africa/) | **Africa AI engine**      | Neural models written in `.anaf`, datasets, architecture documentation     |

Inspired by the open-source spirit of Linux: strip away the bloat, keep everything transparent, and let contributors improve both halves without breaking each other.

## Why annita-africa?

- **Zero Dependencies** — compiles to a single standalone executable using only standard C (`stdio`, `stdlib`, `string`, `math`, `ctype`). No Python, no PyTorch, no packages, no internet.
- **Hardware Friendly** — trains and runs in kilobytes of static RAM on a standard CPU. No GPU required.
- **Unbounded Context, Constant Memory** — `stream Africa` pushes files of any length through a fixed-size recurrent state: 1,000,000+ steps in seconds, O(1) RAM.
- **The Language Builds the Website** — `export_web` bakes Africa's trained weights into one static HTML file with a live in-browser playground: host it anywhere, even GitHub Pages.
- **100% Offline & Private** — your code, data, and trained weights never leave your machine.
- **Strict & Predictable** — fixed arena memory with bounds checking on every input. No dynamic allocation, no pointers in user scripts, no memory-corruption bugs by design.
- **Fully Transparent** — every weight and every learning rule is visible. No black boxes.

## Verified: Africa learns XOR

XOR is the classic problem a single-layer perceptron *cannot* solve. Africa solves it with a real two-layer network and genuine backpropagation. Actual output from `africa/models/xor/train.anaf`:

```text
[Africa] initialized [2 -> 4 -> 1] (sigmoid, recurrent state ready)
[Africa] epoch 1000/10000  loss=0.031505
[Africa] epoch 5000/10000  loss=0.000643
[Africa] epoch 10000/10000  loss=0.000251
[Africa -> p0] 0.0091      <- expected ~0.0
[Africa -> p1] 0.9853      <- expected ~1.0
[Africa -> p2] 0.9854      <- expected ~1.0
[Africa -> p3] 0.0221      <- expected ~0.0
[Africa] saved weights to 'africa_xor.bin' (199728 bytes)
```

`africa/models/xor/verify.anaf` then proves the brain persists: a fresh process loads the saved weights and answers correctly with zero training.

### And on real-world data: Iris flower classification (v0.2)

Actual output from `africa/models/iris/train.anaf` — 150 samples of the Fisher Iris dataset loaded from CSV:

```text
[anaf] skipped header row in 'africa/datasets/iris_onehot.csv'
[anaf] loaded 150 samples from 'africa/datasets/iris_onehot.csv': 4 input col(s) -> 'inputs', 3 target col(s) -> 'targets'
[Africa] epoch 5000/5000  loss=0.013912
[Africa -> setosa] [0.9955, 0.0091, 0.0000]
[Africa -> versicolor] [0.0046, 1.0000, 0.0000]
[Africa -> virginica] [0.0004, 0.0124, 0.9934]
```

### Deep networks and 1M-step streaming (v0.3)

Two hidden layers + ReLU on the same Iris task (`africa/models/iris_relu/train.anaf`) — all three test flowers at 100% confidence:

```text
[Africa -> setosa] [1.0000, 0.0000, 0.0000]
[Africa -> versicolor] [0.0017, 1.0000, 0.0000]
[Africa -> virginica] [0.0000, 0.0000, 1.0000]
```

And the recurrent streamer (`africa/models/context/stream_demo.anaf`) learns next-byte prediction from the interpreter's own source code in constant RAM:

```text
[Africa] streamed 53680 steps from 'lang/src/anaf.c': recent loss=0.014942 (uniform-byte baseline 0.0840) -- state: 32 doubles, O(1) RAM
```

Verified separately: **1,000,000 streamed steps** from a 2.1 MB file in 2.3 seconds — RAM flat, state fixed at 32 doubles.

### The landing page is built by the language itself (v0.4)

`web/landing.anaf` trains Africa on XOR and exports the entire website with one command:

```bash
anaf web\landing.anaf        # writes docs/index.html -- 4.6 KB, zero dependencies
```

The generated page embeds Africa's real trained weights and a tiny JavaScript forward pass, so visitors test the AI live in their browser — server-free and offline-capable. Verified with Node: the embedded JS reproduces the XOR truth table exactly (0.01 / 0.98 / 0.98 / 0.02). Once published, the page lives at `https://an-nita-llc.github.io/anaf/` (GitHub Pages serving `docs/` from `main`).

## Quickstart

### 1. Build the `anaf` engine

**Windows (MinGW/GCC):**
```bat
gcc lang\src\anaf.c -O2 -o anaf.exe
```

**Linux / macOS:**
```bash
cc lang/src/anaf.c -O2 -lm -o anaf
```

(TinyCC works too: `tcc lang/src/anaf.c -O2 -o anaf` — the whole engine is small.)

### 2. Run Africa's first test (from the repository root)

```bash
# Windows
anaf.exe africa\models\xor\train.anaf

# Linux / macOS
./anaf africa/models/xor/train.anaf
```

The script itself is plain annita_africa:

```text
// Boot Africa: 2 inputs, 4 hidden neurons, 1 output
init Africa [2 -> 4 -> 1]

// XOR truth table (4 rows, flat-packed)
data inputs  = [0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0]
data targets = [0.0, 1.0,  1.0, 0.0]

// Train for 10,000 epochs at learning rate 0.5
train Africa(inputs, targets) epochs=10000 lr=0.5

// Test all four cases
predict Africa([0.0, 0.0]) -> p0
predict Africa([0.0, 1.0]) -> p1
predict Africa([1.0, 0.0]) -> p2
predict Africa([1.0, 1.0]) -> p3

speak p0
speak p1
speak p2
speak p3

// Persist Africa's trained weights to disk
save Africa "africa_xor.bin"
```

## Language Reference (v0.3)

One command per line. `//` starts a comment. Full details in [`lang/docs/SPEC.md`](lang/docs/SPEC.md).

| Command | Description |
| :--- | :--- |
| `init Africa [d0 -> ... -> dK] [sigmoid\|relu\|tanh]` | Allocates a multi-layer network (up to 4 hidden layers, 64 neurons each) in static memory. |
| `data <name> = [v1, v2, ...]` | Declares a flat tensor in static memory (max 4096 elements). |
| `let <name> = <number or array>` | Same as `data`, for scalars or tensors. |
| `train Africa(X, Y) epochs=N lr=F [stateful]` | Trains with real backpropagation (MSE loss); `stateful` treats rows as a sequence through the recurrent state. |
| `predict Africa([v1, ...]) -> out [stateful]` | Runs a forward pass; `stateful` uses and advances the recurrent state. |
| `speak <var> [max=N]` | Prints a scalar or tensor; `max=N` caps the output budget. |
| `stream Africa "<file>" [steps=N] [lr=F] [learn]` | Streams a file through the recurrent state in O(1) RAM (default cap 1,000,000 steps); `learn` trains next-step prediction. |
| `reset Africa` | Zeros the recurrent state. |
| `save Africa "<file>"` | Serializes the brain (versioned format with magic header). |
| `load Africa "<file>"` | Loads and validates a previously saved brain. |
| `load_csv <X>, <Y> "<file>" <n>` | Loads a numeric CSV: first `n` columns → X tensor, remaining → Y tensor. Header row auto-detected. |
| `export_web "<file>" title="..."` | Bakes the trained brain into one static HTML page with a live in-browser playground. |

Every input is bounds-checked: malformed scripts fail with a line number instead of corrupting memory.

## Repository Layout

```text
anaf/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated build + AI verification on every push
├── lang/                          # PROJECT 1: The annita_africa Programming Language
│   ├── src/
│   │   └── anaf.c                 # Core runtime & static memory engine
│   ├── tests/
│   │   ├── bounds_check.anaf      # Language & memory safety stress test
│   │   ├── invalid_dimension.anaf # Must-fail: dimensions exceed static limits
│   │   ├── invalid_tensor.anaf    # Must-fail: non-numeric tensor element
│   │   ├── invalid_csv.anaf       # Must-fail: non-numeric CSV field
│   │   ├── invalid_activation.anaf# Must-fail: unknown activation keyword
│   │   └── bad_data.csv           # Malformed CSV used by invalid_csv.anaf
│   └── docs/
│       └── SPEC.md                # Formal v0.3 Language Specification
├── africa/                        # PROJECT 2: The Africa AI Engine (built with .anaf)
│   ├── models/
│   │   ├── xor/
│   │   │   ├── train.anaf         # XOR training pipeline
│   │   │   └── verify.anaf        # Persistence & inference test
│   │   ├── iris/
│   │   │   └── train.anaf         # Real-world 3-class classification from CSV
│   │   ├── iris_relu/
│   │   │   └── train.anaf         # Deep two-hidden-layer ReLU network on Iris
│   │   └── context/
│   │       └── stream_demo.anaf   # 1M-step recurrent streaming in O(1) RAM
│   ├── datasets/
│   │   ├── iris.csv               # Fisher Iris (raw, with species label)
│   │   └── iris_onehot.csv        # Iris with one-hot-encoded targets
│   └── docs/
│       └── ARCHITECTURE.md        # Neural math & backpropagation spec
├── web/
│   └── landing.anaf               # Generates the landing page (trains + exports)
├── docs/
│   └── index.html                 # Generated landing page (GitHub Pages artifact)
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md                # Contributor guidelines & PR rules
├── LICENSE                        # GNU GPLv3
└── README.md
```

## CI & Verification

Every push runs [GitHub Actions](.github/workflows/ci.yml), which automatically:

1. Compiles `lang/src/anaf.c` with strict `-Wall -Wextra`
2. Runs the language stress test (multi-row tensors, output budget)
3. Trains Africa on XOR and **asserts the learned values** (convergence gate)
4. Trains Africa on the real Iris CSV dataset and **asserts classification confidence**
5. Trains a deep two-hidden-layer ReLU network on Iris and **asserts confidence**
6. Streams the interpreter's own source through the recurrent state and **asserts the loss beats the uniform-byte baseline**
7. Exports the landing page from `web/landing.anaf` and **asserts the generated HTML contains the playground**
8. Verifies the saved brain loads and answers correctly in a fresh process
9. Confirms malformed scripts, tensors, CSVs, activations, and export options are rejected safely with exit code 1

## Branch Model

- **`main`** — always holds the stable, verified release of both `lang/` and `africa/`
- **`dev/lang`** — language & runtime development
- **`dev/africa`** — models & neural architecture development

## Roadmap

- [x] **v0.1** — Standalone C interpreter, static arena memory, two-layer MLP with backpropagation, binary weight persistence (`save`/`load`), CI verification gate.
- [x] **v0.2** — CSV dataset loader (`load_csv`) with header detection and strict validation; Iris classification on real data.
- [x] **v0.3** — Multi-hidden-layer networks; `sigmoid`/`relu`/`tanh` activations; recurrent state (`stateful` train/predict, `reset`); `stream Africa` (1M+ steps, O(1) RAM); `speak max=N` output budget; versioned brain files.
- [x] **v0.4** — `export_web`: the language builds its own landing page — trained weights baked into one static HTML file with a live in-browser playground.
- [ ] **v0.5** — Text/code tokenizer; full BPTT and GRU-style cells; mini-batching and learning-rate decay.
- [ ] **v0.6** — Transpiler mode (`anaf build script.anaf`) producing standalone native binaries.
- [ ] **v0.7** — Self-hosting: rewrite the interpreter in annita_africa itself.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Short version: standard C only, no dynamic allocation, bounds-check everything, keep CI green.

## License

Licensed under the **GNU General Public License v3.0** — ensuring annita_africa and Africa remain free and open-source forever. See [LICENSE](LICENSE).
