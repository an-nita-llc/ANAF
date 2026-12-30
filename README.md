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
- **100% Offline & Private** — your code, data, and trained weights never leave your machine.
- **Strict & Predictable** — fixed arena memory with bounds checking on every input. No dynamic allocation, no pointers in user scripts, no memory-corruption bugs by design.
- **Fully Transparent** — every weight and every learning rule is visible. No black boxes.

## Verified: Africa learns XOR

XOR is the classic problem a single-layer perceptron *cannot* solve. Africa solves it with a real two-layer network and genuine backpropagation. Actual output from `africa/models/xor/train.anaf`:

```text
[Africa] initialized [2 -> 4 -> 1] in static memory
[Africa] epoch 1000/10000  loss=0.007077
[Africa] epoch 5000/10000  loss=0.000457
[Africa] epoch 10000/10000  loss=0.000188
[Africa -> p0] 0.0127      <- expected ~0.0
[Africa -> p1] 0.9841      <- expected ~1.0
[Africa -> p2] 0.9892      <- expected ~1.0
[Africa -> p3] 0.0148      <- expected ~0.0
[Africa] saved weights to 'africa_xor.bin'
```

`africa/models/xor/verify.anaf` then proves the brain persists: a fresh process loads the saved weights and answers correctly with zero training.

### And on real-world data: Iris flower classification (v0.2)

Actual output from `africa/models/iris/train.anaf` — 150 samples of the Fisher Iris dataset loaded from CSV:

```text
[anaf] skipped header row in 'africa/datasets/iris_onehot.csv'
[anaf] loaded 150 samples from 'africa/datasets/iris_onehot.csv': 4 input col(s) -> 'inputs', 3 target col(s) -> 'targets'
[Africa] epoch 5000/5000  loss=0.014761
[Africa -> setosa] [0.9956, 0.0059, 0.0000]
[Africa -> versicolor] [0.0044, 0.9999, 0.0000]
[Africa -> virginica] [0.0002, 0.0028, 0.9986]
```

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

## Language Reference (v0.2)

One command per line. `//` starts a comment. Full details in [`lang/docs/SPEC.md`](lang/docs/SPEC.md).

| Command | Description |
| :--- | :--- |
| `init Africa [in -> hid -> out]` | Allocates a two-layer network in static memory (deterministic random weights). |
| `data <name> = [v1, v2, ...]` | Declares a flat tensor in static memory (max 1024 elements). |
| `let <name> = <number or array>` | Same as `data`, for scalars or tensors. |
| `train Africa(X, Y) epochs=N lr=F` | Trains with real backpropagation (sigmoid activation, MSE loss). |
| `predict Africa([v1, ...]) -> out` | Runs a forward pass and stores the result tensor. |
| `speak <var>` | Prints a scalar or tensor to stdout. |
| `save Africa "<file>"` | Serializes Africa's weights to a binary file. |
| `load Africa "<file>"` | Loads and validates a previously saved brain. |
| `load_csv <X>, <Y> "<file>" <n>` | Loads a numeric CSV: first `n` columns → X tensor, remaining → Y tensor. Header row auto-detected. |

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
│   │   └── bad_data.csv           # Malformed CSV used by invalid_csv.anaf
│   └── docs/
│       └── SPEC.md                # Formal v0.2 Language Specification
├── africa/                        # PROJECT 2: The Africa AI Engine (built with .anaf)
│   ├── models/
│   │   ├── xor/
│   │   │   ├── train.anaf         # XOR training pipeline
│   │   │   └── verify.anaf        # Persistence & inference test
│   │   └── iris/
│   │       └── train.anaf         # Real-world 3-class classification from CSV
│   ├── datasets/
│   │   ├── iris.csv               # Fisher Iris (raw, with species label)
│   │   └── iris_onehot.csv        # Iris with one-hot-encoded targets
│   └── docs/
│       └── ARCHITECTURE.md        # Neural math & backpropagation spec
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md                # Contributor guidelines & PR rules
├── LICENSE                        # GNU GPLv3
└── README.md
```

## CI & Verification

Every push runs [GitHub Actions](.github/workflows/ci.yml), which automatically:

1. Compiles `lang/src/anaf.c` with strict `-Wall -Wextra`
2. Runs the language stress test (multi-row tensors)
3. Trains Africa on XOR and **asserts the learned values** (convergence gate)
4. Trains Africa on the real Iris CSV dataset and **asserts classification confidence**
5. Verifies the saved brain loads and answers correctly in a fresh process
6. Confirms malformed scripts and malformed CSVs are rejected safely with exit code 1

## Branch Model

- **`main`** — always holds the stable, verified release of both `lang/` and `africa/`
- **`dev/lang`** — language & runtime development
- **`dev/africa`** — models & neural architecture development

## Roadmap

- [x] **v0.1** — Standalone C interpreter, static arena memory, two-layer MLP with backpropagation, binary weight persistence (`save`/`load`), CI verification gate.
- [x] **v0.2** — CSV dataset loader (`load_csv`) with header detection and strict validation; Iris classification on real data.
- [ ] **v0.3** — Configurable activations (`relu`, `tanh`); multi-hidden-layer architectures; versioned, portable brain file format.
- [ ] **v0.4** — Transpiler mode (`anaf build script.anaf`) producing standalone native binaries.
- [ ] **v0.5** — Self-hosting: rewrite the interpreter in annita_africa itself.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Short version: standard C only, no dynamic allocation, bounds-check everything, keep CI green.

## License

Licensed under the **GNU General Public License v3.0** — ensuring annita_africa and Africa remain free and open-source forever. See [LICENSE](LICENSE).
