# annita-africa

**An ultra-lightweight, AI-native programming language and standalone neural engine, built from scratch in C — zero dependencies, zero GPUs, zero cloud.**

![CI](https://github.com/an-nita-llc/ANAF/actions/workflows/ci.yml/badge.svg)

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
- **It Talks Back** — `chat Africa` opens an interactive conversation in your terminal, and `export_web ... layout="chat"` ships that same conversation to the web: bubbles, turn-by-turn input, and recurrent memory running entirely in the visitor's browser.
- **It Answers Questions** — `qa Africa` is word-level neural Q&A over a curated knowledge base, with an honest confidence floor and held-out-tested generalization (10/10 unseen phrasings) — and `web/qa.anaf` ships the same Q&A to a webpage where visitors ask in words.
- **100% Offline & Private** — your code, data, and trained weights never leave your machine.
- **Strict & Predictable** — fixed arena memory with bounds checking on every input. No dynamic allocation, no pointers in user scripts, no memory-corruption bugs by design.
- **Fully Transparent** — every weight and every learning rule is visible. No black boxes.

## Verified: Africa learns XOR

XOR is the classic problem a single-layer perceptron *cannot* solve. Africa solves it with a real two-layer network and genuine backpropagation. Actual output from `africa/models/xor/train.anaf`:

```text
[Africa] initialized [2 -> 4 -> 1] (sigmoid, recurrent state ready)
[Africa] epoch 1000/10000  loss=0.043226
[Africa] epoch 5000/10000  loss=0.000630
[Africa] epoch 10000/10000  loss=0.000262
[Africa -> p0] 0.0154      <- expected ~0.0
[Africa -> p1] 0.9840      <- expected ~1.0
[Africa -> p2] 0.9844      <- expected ~1.0
[Africa -> p3] 0.0176      <- expected ~0.0
[Africa] saved weights to 'africa_xor.bin' (199728 bytes)
```

`africa/models/xor/verify.anaf` then proves the brain persists: a fresh process loads the saved weights and answers correctly with zero training.

### And on real-world data: Iris flower classification (v0.2)

Actual output from `africa/models/iris/train.anaf` — 150 samples of the Fisher Iris dataset loaded from CSV:

```text
[anaf] skipped header row in 'africa/datasets/iris_onehot.csv'
[anaf] loaded 150 samples from 'africa/datasets/iris_onehot.csv': 4 input col(s) -> 'inputs', 3 target col(s) -> 'targets'
[Africa] epoch 5000/5000  loss=0.014109
[Africa -> setosa] [0.9965, 0.0077, 0.0000]
[Africa -> versicolor] [0.0040, 1.0000, 0.0000]
[Africa -> virginica] [0.0003, 0.0003, 0.9998]
```

### Deep networks and 1M-step streaming (v0.3)

Two hidden layers + ReLU on the same Iris task (`africa/models/iris_relu/train.anaf`) — all three test flowers at 100% confidence:

```text
[Africa -> setosa] [1.0000, 0.0000, 0.0000]
[Africa -> versicolor] [0.0000, 1.0000, 0.0000]
[Africa -> virginica] [0.0000, 0.0000, 1.0000]
```

And the recurrent streamer (`africa/models/context/stream_demo.anaf`) learns next-byte prediction from the interpreter's own source code in constant RAM:

```text
[Africa] streamed 89830 steps from 'lang/src/anaf.c': recent loss=0.014860 (uniform-byte baseline 0.0840) -- state: 32 doubles, O(1) RAM
```

Verified separately: **1,000,000 streamed steps** from a 2.1 MB file in 2.3 seconds — RAM flat, state fixed at 32 doubles. (The step count grows with the engine itself — the demo streams the interpreter's own source, so it changes whenever the engine does.)

### The landing page is built by the language itself (v0.4; chat + design system in v0.5)

`web/landing.anaf` trains Africa on XOR and exports the entire website with one command:

```bash
anaf web\landing.anaf        # writes docs/index.html -- ~9.4 KB, zero dependencies
```

The generated page is a **chat interface**: visitors send messages and Africa answers using its real trained weights, with recurrent memory carried across turns — all in the visitor's browser, server-free. The design lives in the language too: four themes (`midnight`, `daylight`, `emerald`, `sunset`) cycled by the ☼ button, custom `accent=` colors, `layout="card|chat"`, labeled inputs/outputs, gradient headline, soft shadows, and responsive CSS down to phones. Verified with Node: the embedded JS reproduces the XOR truth table *and* its cross-turn memory.

> **"Why HTML? Isn't that another language?"** No — HTML is the *browser's* machine code, exactly like a standalone `.exe` is your computer's. Your `.anaf` script is the source; our compiler emits every byte of the page. Open view-source: weights, forward pass, styles — all generated by annita_africa alone.

The page lives at `https://an-nita-llc.github.io/ANAF/` — plus `iris.html`, the same chat interface on real flower data (light theme): `https://an-nita-llc.github.io/ANAF/iris.html`.

### Africa holds a conversation (v0.5)

`africa/models/chat/demo.anaf` trains a recurrent net on a cyclic sequence, resets its memory, then `chat Africa` hands the conversation to you — an actual session:

```text
[Africa] chat started (1 input(s) -> 1 output(s), stateful).
[you] > 0.9
[Africa] 0.9436
[you] > not_a_number
[anaf] couldn't parse that -- give me exactly 1 number(s), comma-separated (or 'quit').
[you] > 0.5
[Africa] 0.1771
[you] > quit
[Africa] bye.
```

### And on real African weather data (v0.5)

`tools/fetch_data.ps1` pulls 2024 daily records for Monrovia, Liberia from the Open-Meteo archive (CC-BY 4.0, no API key), normalizes every column to [0,1], and documents license + retrieval date in `africa/datasets/SOURCES.md`. Africa's next-day temperature model beats the mean-prediction baseline **4.5×**:

```text
[anaf] loaded 365 samples from 'africa/datasets/african_macro/monrovia_temp_pairs.csv': ...
[Africa] epoch 3000/3000  loss=0.013090
[Africa -> tomorrow] 0.4979
```

A second generated page — `docs/iris.html` (light theme, species + measurement labels) — classifies flowers live at `https://an-nita-llc.github.io/ANAF/iris.html`.

### Africa answers questions (v0.6)

The engine now understands **words**. `tools/build_qa_dataset.ps1` compiles a curated knowledge base (Liberia + Africa facts: 14 answers, 62-word vocabulary, 49 training rows) into a vocabulary file and a multi-hot training CSV; `africa/models/qa/qa.anaf` trains a small network to score answers; `qa Africa` holds an interactive Q&A session:

```text
[africa] Q&A mode -- ask a question in words (62-word vocabulary). 'quit' to end.
[you] > what is the capital of liberia
[africa] monrovia is the capital of liberia  (99% confident)
[you] > hello
[africa] hello! i am africa, a small neural network -- ask me about liberia or africa  (99% confident)
[you] > what is the boiling point of water
[africa] i do not know that yet -- ask about the capital flag language independence currency rivers mountains desert or say hello
```

**Honest boundaries:** Africa answers from the knowledge base it trained on. Questions it can't match confidently (below a 30% floor) get the honest fallback instead of a guess — and unknown words get a helpful hint. `tools/test_qa.ps1` measures **held-out accuracy on 10 unseen phrasings: 10/10**, including the fallback case. To teach Africa more, edit `$KB` in the builder and re-run it.

**In the browser (v0.7):** [`web/qa.anaf`](web/qa.anaf) exports the same Q&A as a webpage — [an-nita-llc.github.io/ANAF/qa.html](https://an-nita-llc.github.io/ANAF/qa.html), emerald theme. `export_web` detects the loaded vocabulary and embeds the word table, the answers, and a JavaScript tokenizer: visitors ask questions in words and get the same confident answers behind the same honest 30% floor — all client-side, answer texts double-escaped against injection. The numbers chat on the landing page now points to it whenever you type letters. Node-verified: capital → 99%, boiling point → fallback, unknown words → hint.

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
| `chat Africa` | Interactive stdin/stdout conversation; the recurrent state carries memory across turns. |
| `load_vocab "<file>"` | Loads word/answer tables for `qa Africa` (word-level Q&A). |
| `qa Africa` | Interactive word-level question answering with confidence + honest fallback. |
| `export_web "<file>" title="..."` | Bakes the trained brain into one static HTML page: chat or card playground, 4 themes + accent, responsive design; auto Q&A mode when a vocabulary is loaded. |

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
│   │   ├── invalid_csv_cols.anaf  # Must-fail: "1junk" column count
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
│   │   ├── context/
│   │   │   └── stream_demo.anaf   # 1M-step recurrent streaming in O(1) RAM
│   │   ├── chat/
│   │   │   ├── demo.anaf          # Interactive conversation (recurrent memory)
│   │   │   └── sine_sequence.csv  # Demo fixture: cyclic sequence to learn
│   │   ├── weather/
│   │   │   └── predict_temp.anaf  # Real Monrovia weather: next-day temperature
│   │   └── qa/
│   │       └── qa.anaf            # Word-level Q&A over a curated knowledge base
│   ├── datasets/
│   │   ├── SOURCES.md             # Every dataset: URL, retrieval date, license
│   │   ├── iris.csv               # Fisher Iris (raw, with species label)
│   │   ├── iris_onehot.csv        # Iris with one-hot-encoded targets
│   │   ├── qa/                    # Generated: vocab + train CSV + held-out tests
│   │   └── african_macro/         # Monrovia weather + Liberia indicators
│   └── docs/
│       └── ARCHITECTURE.md        # Neural math & backpropagation spec
├── web/
│   ├── landing.anaf               # Generates the landing page (trains + exports)
│   ├── iris.anaf                  # Generates the Iris demo page
│   └── qa.anaf                    # Generates the word Q&A page
├── docs/
│   ├── index.html                 # Generated landing page (GitHub Pages artifact)
│   ├── iris.html                  # Generated Iris demo page
│   └── qa.html                    # Generated word Q&A page
├── tools/
│   ├── fetch_data.ps1             # Public dataset pipeline (fetch / clean / normalize)
│   ├── build_qa_dataset.ps1       # Builds the word Q&A knowledge base
│   └── test_qa.ps1                # Honest held-out QA evaluation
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
7. Exports the landing chat page and the Iris demo page, **asserting the conversation UI, recurrent-weight export, theme cycle, and labels are present**
8. Exports the word Q&A page and **asserts the embedded vocabulary, answers, and question UI**
9. Trains on real Monrovia weather data and **asserts the loss beats the mean-prediction baseline**
10. Runs a piped `chat Africa` conversation and **asserts Africa responds**
11. Runs a live `qa Africa` session and **asserts factual answers plus the honest fallback**
12. Verifies the saved brain loads and answers correctly in a fresh process
13. Confirms malformed scripts, tensors, CSVs, activations, and export options are rejected safely with exit code 1
14. Corrupts a brain file two ways (flipped weight bytes, appended garbage) and **asserts both are rejected**

## Branch Model

- **`main`** — always holds the stable, verified release of both `lang/` and `africa/`
- **`dev/lang`** — language & runtime development
- **`dev/africa`** — models & neural architecture development

## Roadmap

- [x] **v0.1** — Standalone C interpreter, static arena memory, two-layer MLP with backpropagation, binary weight persistence (`save`/`load`), CI verification gate.
- [x] **v0.2** — CSV dataset loader (`load_csv`) with header detection and strict validation; Iris classification on real data.
- [x] **v0.3** — Multi-hidden-layer networks; `sigmoid`/`relu`/`tanh` activations; recurrent state (`stateful` train/predict, `reset`); `stream Africa` (1M+ steps, O(1) RAM); `speak max=N` output budget; versioned brain files.
- [x] **v0.4** — `export_web`: the language builds its own landing page — trained weights baked into one static HTML file with a live in-browser playground.
- [x] **v0.5 (part 1)** — `chat Africa` conversational I/O with recurrent memory (terminal + **in-browser chat interface**); design system in the language (4 themes, accent colors, layouts, responsive CSS, labeled inputs/outputs); real-data pipeline (Monrovia weather via Open-Meteo + Liberia indicators via World Bank, normalized, license-documented).
- [x] **v0.6** — Word-level question answering: `load_vocab` + `qa Africa` neural retrieval over a curated Liberia/Africa knowledge base, confidence-floor honest fallback, held-out-tested generalization (10/10); dataset builder + evaluator tooling.
- [x] **v0.7** — Web Q&A mode: `export_web` detects a loaded vocabulary and exports a word-answering chat page (`docs/qa.html`); the numbers chat hints to it on letters; answer texts are double-escaped (JS literal + runtime HTML).
- [ ] **v0.8** — Generation, the right way: words → sentences → your own small language model. An embedding layer lands first (one-hot tensors inflate ~35× — the 4096-element cap fits only ~117 characters), then a character-level model + sampling for open-ended answers; GRU-style cells; mini-batching and learning-rate decay.
- [ ] **v0.6** — Transpiler mode (`anaf build script.anaf`) producing standalone native binaries.
- [ ] **v0.7** — Self-hosting: rewrite the interpreter in annita_africa itself.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Short version: standard C only, no dynamic allocation, bounds-check everything, keep CI green.

## License

Licensed under the **GNU General Public License v3.0** — ensuring annita_africa and Africa remain free and open-source forever. See [LICENSE](LICENSE).
