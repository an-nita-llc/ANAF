# annita_africa & Africa

**An ultra-lightweight, AI-native programming language (`.anaf`) and standalone neural engine, built from scratch in C — zero dependencies, zero GPUs, zero cloud.**

Inspired by the open-source spirit of Linux, **annita_africa** strips away the bloat of general-purpose languages and heavy AI frameworks. Neural networks, static tensor memory, and backpropagation are built directly into the core syntax. There is nothing to install, nothing to import, and nothing to rent.

## Why annita_africa?

- **Zero Dependencies** — compiles to a single standalone executable using only standard C (`stdio`, `stdlib`, `string`, `math`, `ctype`). No Python, no PyTorch, no packages, no internet.
- **Hardware Friendly** — trains and runs in kilobytes of static RAM on a standard CPU. No GPU required.
- **100% Offline & Private** — your code, data, and trained weights never leave your machine.
- **Strict & Predictable** — fixed arena memory with bounds checking on every input. No dynamic allocation, no pointers in user scripts, no memory-corruption bugs by design.
- **Fully Transparent** — every weight and every learning rule is visible. No black boxes.

## Verified: Africa learns XOR

XOR is the classic problem that a single-layer perceptron *cannot* solve. Africa solves it with a real 2-layer network and genuine backpropagation. Actual output from `examples/xor.anaf`:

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

`examples/verify_load.anaf` then proves the brain persists: a fresh process loads the saved weights and answers correctly with zero training.

## Quickstart

### 1. Build the `anaf` engine

**Windows (MinGW/GCC):**
```bat
gcc src\anaf.c -O2 -o anaf.exe
```

**Linux / macOS:**
```bash
cc src/anaf.c -O2 -lm -o anaf
```

(TinyCC works too: `tcc src/anaf.c -O2 -o anaf` — the whole engine is small enough to fit in under a megabyte.)

### 2. Run your first AI script

```bash
# Windows
anaf.exe examples\xor.anaf

# Linux / macOS
./anaf examples/xor.anaf
```

The script itself (`examples/xor.anaf`) is plain annita_africa:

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

## Language Reference (v0.1)

One command per line. `//` starts a comment.

| Command | Description |
| :--- | :--- |
| `init Africa [in -> hid -> out]` | Allocates a 2-layer network in static memory (weights randomized, deterministic seed). |
| `data <name> = [v1, v2, ...]` | Declares a flat tensor in static memory (max 1024 elements). |
| `let <name> = <number or array>` | Same as `data`, for scalars or tensors. |
| `train Africa(X, Y) epochs=N lr=F` | Trains with real backpropagation (sigmoid activation, MSE loss). |
| `predict Africa([v1, ...]) -> out` | Runs a forward pass and stores the result tensor. |
| `speak <var>` | Prints a scalar or tensor to stdout. |
| `save Africa "<file>"` | Serializes Africa's weights to a binary file. |
| `load Africa "<file>"` | Loads and validates a previously saved brain. |

Every input is bounds-checked: malformed scripts fail with a line number instead of corrupting memory.

## Project Structure

```text
annita-africa/
├── src/
│   └── anaf.c              # The v0.1 interpreter (single file, zero dependencies)
├── examples/
│   ├── xor.anaf            # Trains Africa on XOR and saves its brain
│   └── verify_load.anaf    # Proves the saved brain persists across processes
├── .gitignore
├── LICENSE                 # GNU GPLv3
└── README.md
```

## Roadmap

- [x] **v0.1** — Standalone C interpreter, static arena memory, 2-layer MLP with backpropagation, binary weight persistence (`save`/`load`).
- [ ] **v0.2** — CSV dataset loader (`load_csv`) for training on real-world tabular datasets.
- [ ] **v0.3** — Configurable activations (`relu`, `tanh`) and multi-hidden-layer architectures.
- [ ] **v0.4** — Transpiler mode (`anaf build script.anaf`) producing standalone native binaries.
- [ ] **v0.5** — Self-hosting: rewrite the interpreter in annita_africa itself.

## Contributing

Contributions are welcome — this project lives by the same spirit that built Linux.

1. Fork the repo and create a branch.
2. Keep the core rules intact: **standard C only, no dynamic allocation in the engine, every input bounds-checked.**
3. Add or update an example under `examples/` and make sure it runs.
4. Open a pull request describing what you changed and why.

Good first tasks: new activation functions, CSV loading, better error messages, more examples.

## License

Licensed under the **GNU General Public License v3.0** — ensuring annita_africa and Africa remain free and open-source forever. See [LICENSE](LICENSE).
