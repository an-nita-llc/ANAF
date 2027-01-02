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
- **A Whole Website, One Command** — `export_site` generates the full multi-page site: splash, onboarding deck, AI + language info pages, and an AnnitaPlug-style live chat — all baked into static HTML/CSS/JS, no server, no login.
- **It Talks Back** — `chat Africa` opens an interactive conversation in your terminal, and `export_web ... layout="chat"` ships that same conversation to the web: bubbles, turn-by-turn input, and recurrent memory running entirely in the visitor's browser.
- **It Answers Questions** — `qa Africa` is word-level neural Q&A over a curated **Pan-African** knowledge base (148 words, 52 answers: Liberian counties, regional blocs AU/ECOWAS/EAC/SADC, capitals, landmarks, and greetings across nine African languages), with an honest confidence floor and held-out-tested generalization (**43/43 unseen phrasings**) — and the website's chat runs the same brain live from a quantized shard. *Built in Liberia for all of Africa — and low-resource hardware everywhere.*
- **It Writes Its Own Language** — `train_chars` + `generate Africa`: a character-level model with a softmax cross-entropy head, trained on the repo's own `.anaf` source — 58% top-1 next-character accuracy, perplexity 5.0 (uniform = 64) — with deterministic seeded sampling, temperature, top-k and a repetition penalty.
- **Quantized brains, million-parameter ceiling** — Brain v5 files are portable little-endian layouts with `q8`/`q4` per-group quantization: a 1.05M-parameter model trains end-to-end on a laptop in ~26 s and ships as a 668 KB file; the engine's ceiling is now ~2.4M parameters in ~30 MB of (lazily-touched) static memory.
- **Sharded brain runtime** — the chat fetches its brain as a v5 q8 shard (`anaf_qa.w5`) and dequantizes it client-side: the same format and loader work at any model size, so the site can serve 1M–100M parameter shards from static hosting with zero server.
- **A causal transformer engine** — `init Transformer` builds a byte-level decoder-only transformer (embeddings, pre-norm RMSNorm, causal self-attention, GELU FFN, weight-tied LM head) with full analytical backpropagation; `train_lm` trains it on raw bytes, `generate Transformer` samples autoregressively, and `gradcheck`/`check_causal` verify the backward pass and the causal mask as first-class gates. v5 `save`/`load`/`merge` support transformer weights — the structure the open-weight converter (Qwen/SmolLM → anaf) will target.
- **It drafts its own programs** — `judge` audits any `.anaf` file's syntax line by line (never executes); `draft Africa` samples K candidate programs, judges every line, and prints the best with per-line verdicts — validity-gated generation that is honest about what parses.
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

### The whole website, one command (v0.8)

`web/site.anaf` trains the QA brain and bakes a complete multi-page site into `docs/`:

```bash
anaf.exe web\site.anaf    # writes docs/index.html, ai.html, language.html,
                          # chat.html + site.css, site.js
```

- **index.html** — splash/loading screen → a 5-slide onboarding deck (remembered via `localStorage`; skip/back/next/swipe/keyboard) → landing with the engine's live stats
- **ai.html** — the AI page: real topology, activation, parameter count, final loss, vocabulary, brain size, how-it-works, and an honest "what Africa is not" box
- **language.html** — rendered from the engine's own command registry + the real compile-time limits: the language documents itself, so the page cannot drift from the code
- **chat.html** — AnnitaPlug-style live chat: bubbles, confidence bars, suggested questions, honest fallback — the trained word model baked into the page, no server, no login
- **site.css / site.js** — the shared light/dark design system and runtime (theme, nav, splash, onboarding, chat)

Chat semantics match the terminal `qa Africa` exactly (30% confidence floor, last-answer fallback, unknown-word hint) — verified in Node against the baked weights: capital → 99% monrovia, hello → 99%, flag → 95%, boiling point → honest fallback.

### Africa writes its own language (v0.9)

The engine's first generative step: a fixed 64-character alphabet (space, newline, a–z, 0–9, code punctuation), next-character training through the recurrent state, and seeded autoregressive sampling. Africa's homework is the repository's own `.anaf` source files.

```bash
anaf.exe africa\models\gen\gen.anaf    # trains, scores, generates, saves
```

Actual output (held-out text = the XOR training script):

```text
[africa] scored 933 positions: top-1 next-char accuracy 48.87% (uniform baseline 1.56%), mean MSE 0.648883
[Africa] generating 240 characters (temperature=0.80, top_k=6, repeat_penalty=1.50, seed=42):
 the ct lafrica africa ta the berstallongered
    tortse the be the 0.0, 0.0, 1.
, 0.0,00 1.
, the ct the comblabonputs)st bade" s)
  toris bain teons shab_tst bororot africa [anguts anputals bab_ts anaf -> gert 0.0, the cos sxersed
```

Look closely: the model has learned real `.anaf` shapes — `0.0, 0.0, 1.` (the XOR data rows), `africa [ ... -> ... ]` (topology brackets), `anaf ->`, quoted strings, digits and commas. It is **style, not semantics** — with MSE-on-one-hot training and a 48-neuron Elman layer, that is the honest ceiling of part 1; part 2 (softmax + cross-entropy head, GRU cells, validity-gated generation) is what turns dreaming into drafting.

- **Sampling knobs:** `temperature` (sharpness), `top_k` (candidate cutoff), `repeat_penalty` (kills "the the the" collapse), `seed` (byte-identical reruns), `prompt="..."` (warm the state before sampling).
- **Honest limits:** 64-character alphabet, case-folded; unknown characters fold to space; generated text is a style sample, not runnable code — until validity tooling (part 2) scores candidates with `train`/`predict` before showing them.
- **Determinism:** same script + seed + brain → byte-identical output (CI runs the whole pipeline twice and diffs).

### The judge arrives (v0.10)

Part 2 of generation: a **softmax cross-entropy head** (`init Africa [64 -> H -> 64] ce`, brain format v4), **learning-rate decay**, a **static syntax judge**, and **validity-gated drafting**. The alphabet now includes the keyword letters `A` and `F`, so generated text can spell `Africa`.

```bash
anaf.exe africa\models\gen\gen.anaf    # trains (500 epochs), scores, generates, drafts twice, saves
```

Actual held-out numbers (the XOR training script as unseen text, 24-file corpus):

```text
[africa] scored 933 positions: top-1 next-char accuracy 58.20% (uniform baseline 1.56%), mean CE 1.611801 nats, perplexity 5.0 (uniform = 64)
```

The gate at work — `draft Africa` samples 4 candidate programs, judges every line statically, prints the best:

```text
[Africa] best candidate #0 (seed 3): 4/6 lines valid, 0/2 non-comment lines valid
  1 BAD |  iris thery wo ctinpocoandelleth bona rie rochatwe rontwarno bor.cols Africa_qatoces octexiclute ...
  2 ok  | //  rainguters fugerowhite po sels= satained angerest flord bexpontion ly tre rtayeroin Africa(qit ...
  3 ok  | //  the woror trortmord.anaf -- monows/o non geronoult_t_comutethe tr=") otrontge frown Africa'qatoat ...
  4 BAD | train
[africa] honest note: not every code line parses yet -- the model is still learning syntax
```

At 53% next-char accuracy the drafts show real command shapes (`train`, `Africa(`, brackets, quoted paths) but don't parse end-to-end yet — and the judge says so plainly instead of pretending. That is the point of the gate: **the model proposes, the grammar disposes.** Comment-only spam can't win (candidates with code lines always outrank them). `judge` also audits your real scripts: CI runs it over every `.anaf` file in the repo and fails on a single invalid line.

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

## Language Reference (v0.8)

One command per line. `//` starts a comment. Full details in [`lang/docs/SPEC.md`](lang/docs/SPEC.md).

| Command | Description |
| :--- | :--- |
| `init Africa [d0 -> ... -> dK] [sigmoid\|relu\|tanh] [ce]` | Allocates a multi-layer network (up to 4 hidden layers, 64 neurons each) in static memory; `ce` selects the softmax cross-entropy head for character models. |
| `data <name> = [v1, v2, ...]` | Declares a flat tensor in static memory (max 4096 elements). |
| `let <name> = <number or array>` | Same as `data`, for scalars or tensors. |
| `train Africa(X, Y) epochs=N lr=F [stateful]` | Trains with real backpropagation (MSE loss); `stateful` treats rows as a sequence through the recurrent state. |
| `predict Africa([v1, ...]) -> out [stateful]` | Runs a forward pass; `stateful` uses and advances the recurrent state. |
| `speak <var> [max=N]` | Prints a scalar or tensor; `max=N` caps the output budget. |
| `stream Africa "<file>" [steps=N] [lr=F] [learn]` | Streams a file through the recurrent state in O(1) RAM (default cap 1,000,000 steps); `learn` trains next-step prediction. |
| `reset Africa` | Zeros the recurrent state. |
| `save Africa "<file>" [quant=f32\|q8\|q4]` | Serializes the brain as a **v5 portable file** (explicit little-endian layout); `q8` ≈ 3.5× and `q4` ≈ 6.3× smaller than f32, verified by round-trip. |
| `load Africa "<file>"` | Loads and validates a brain — auto-detects v5 (portable/quantized) and legacy v4 files; v3 and older are superseded. |
| `load_csv <X>, <Y> "<file>" <n>` | Loads a numeric CSV: first `n` columns → X tensor, remaining → Y tensor. Header row auto-detected. |
| `chat Africa` | Interactive stdin/stdout conversation; the recurrent state carries memory across turns. |
| `load_vocab "<file>"` | Loads word/answer tables for `qa Africa` (word-level Q&A). |
| `qa Africa` | Interactive word-level question answering with confidence + honest fallback. |
| `export_web "<file>" title="..."` | Bakes the trained brain into one static HTML page: chat or card playground, 4 themes + accent, responsive design; auto Q&A mode when a vocabulary is loaded. |
| `export_site "<dir>" title="..." [shard="name.w5"]` | Generates a full multi-page static website into an existing folder: splash + onboarding + landing, AI + language info pages, and a live chat page (requires a trained brain + loaded vocabulary; fails closed without them). With `shard=`, the brain also ships as a v5 q8 file the chat fetches and dequantizes client-side. |
| `train_chars "<corpus>" epochs=N lr=F` | Character-level next-char training (softmax CE head — `init Africa [64 -> H -> 64] ce`; fixed 64-char alphabet; max 262,144 chars; linear lr decay). |
| `generate Africa length=N [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt="..."]` | Seeded autoregressive sampling: softmax log-probs → temperature → repeat penalty → top-k → xorshift32 pick. Deterministic per seed. |
| `score_chars "<file>"` | Honest evaluation: top-1 next-char accuracy, mean CE (nats) and perplexity on a held-out file. |
| `judge "<file>"` | Static syntax audit of a `.anaf` file: per-line verdicts + valid rate; never executes anything. |
| `draft Africa lines=N [best_of=K] [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt="..."]` | Validity-gated generation: samples K candidate programs, judges every line, prints the best with per-line `ok`/`BAD` verdicts. |
| `merge "A" + "B" -> "C" [ratio=F]` | Model soup: blends two v5 brains of identical topology element-wise; the merged brain becomes the live brain. Works for MLP brains and transformers (v0.14). |
| `init Transformer [vocab=256, dim=…, layers=…, ctx=…]` | Byte-level causal transformer LM: token+positional embeddings, pre-norm RMSNorm, causal self-attention (Q/K/V/W_o), GELU FFN, weight-tied LM head (v0.14). |
| `train_lm Transformer("<corpus>") epochs=N lr=F` | Next-token training over raw bytes with full analytical cross-entropy backpropagation; per-chunk SGD with linear lr decay (v0.14). |
| `generate Transformer("<prompt>") max_tokens=N [temp=F] [seed=S] -> name` | Autoregressive byte-level generation; stops at the EOS newline or `max_tokens`; deterministic per seed; the reply is stored for `speak` (v0.14). |
| `save Transformer "<file>" [quant=f32\|q8]` / `load Transformer "<file>"` | v5 serialization for transformer weights (`model_type = 2`) — the structure the open-weight converter will target (v0.14). |
| `check_causal Transformer` / `gradcheck Transformer` | Causal-mask invariance and finite-difference backward-pass verification (v0.14). |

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
│   │   ├── invalid_site_export.anaf# Must-fail: export_site without a vocabulary
│   │   ├── invalid_train_chars.anaf# Must-fail: train_chars on a non-char model
│   │   ├── invalid_generate.anaf  # Must-fail: generate on a non-char model
│   │   ├── invalid_ce_required.anaf# Must-fail: char commands need the `ce` head
│   │   └── bad_data.csv           # Malformed CSV used by invalid_csv.anaf
│   └── docs/
│       └── SPEC.md                # Formal v0.8 Language Specification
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
│   │   ├── qa/
│   │   │   └── qa.anaf            # Word-level Q&A over a curated knowledge base
│   │   └── gen/
│   │       └── gen.anaf           # Character LM: trains, scores, generates (v0.9)
│   ├── datasets/
│   │   ├── SOURCES.md             # Every dataset: URL, retrieval date, license
│   │   ├── anaf_corpus.txt        # Generated: all .anaf sources (char-LM homework)
│   │   ├── iris.csv               # Fisher Iris (raw, with species label)
│   │   ├── iris_onehot.csv        # Iris with one-hot-encoded targets
│   │   ├── qa/                    # Generated: vocab + train CSV + held-out tests
│   │   └── african_macro/         # Monrovia weather + Liberia indicators
│   └── docs/
│       └── ARCHITECTURE.md        # Neural math & backpropagation spec
├── web/
│   ├── landing.anaf               # Generates the single-page landing (trains + exports)
│   ├── iris.anaf                  # Generates the Iris demo page
│   ├── qa.anaf                    # Generates the word Q&A page
│   └── site.anaf                  # Generates the FULL website (splash + onboarding + info + chat)
├── docs/
│   ├── index.html                 # Generated website home: splash + onboarding + landing
│   ├── ai.html                    # Generated AI information page (live engine stats)
│   ├── language.html              # Generated language page (from the command registry)
│   ├── chat.html                  # Generated live chat page (QA brain baked in)
│   ├── site.css                   # Shared design system (light/dark, responsive)
│   ├── site.js                    # Shared runtime (theme, nav, splash, onboarding, chat)
│   ├── iris.html                  # Generated Iris demo page (classic)
│   └── qa.html                    # Generated word Q&A page (classic)
├── tools/
│   ├── fetch_data.ps1             # Public dataset pipeline (fetch / clean / normalize)
│   ├── build_qa_dataset.ps1       # Builds the word Q&A knowledge base
│   ├── build_corpus.ps1           # Builds the .anaf char-LM corpus (LF, no BOM, capped)
│   └── test_qa.ps1                # Honest held-out QA evaluation
├── .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md                # Contributor guidelines & PR rules
├── LICENSE                        # GNU GPLv3
└── README.md
```

## CI & Verification

Every push runs [GitHub Actions](.github/workflows/ci.yml), which automatically:

1. Compiles `lang/src/anaf.c` with strict `-Wall -Wextra -Werror`
2. Runs the language stress test (multi-row tensors, output budget)
3. Trains Africa on XOR and **asserts the learned values** (convergence gate)
4. Trains Africa on the real Iris CSV dataset and **asserts classification confidence**
5. Trains a deep two-hidden-layer ReLU network on Iris and **asserts confidence**
6. Streams the interpreter's own source through the recurrent state and **asserts the loss beats the uniform-byte baseline**
7. Exports the landing chat page and the Iris demo page, **asserting the conversation UI, recurrent-weight export, theme cycle, and labels are present**
8. Exports the word Q&A page and **asserts the embedded vocabulary, answers, and question UI**
9. Exports the full website (v0.8) and **asserts the splash, onboarding deck, chat data block, self-documenting language page, and JS syntax** (`node --check`)
10. Trains on real Monrovia weather data and **asserts the loss beats the mean-prediction baseline**
11. Runs a piped `chat Africa` conversation and **asserts Africa responds**
12. Runs a live `qa Africa` session and **asserts factual answers plus the honest fallback**
13. Verifies the saved brain loads and answers correctly in a fresh process
14. Confirms malformed scripts, tensors, CSVs, activations, and export options are rejected safely with exit code 1
15. Corrupts a brain file two ways (flipped weight bytes, appended garbage) and **asserts both are rejected**
16. Trains the character LM on the committed `.anaf` corpus and **asserts held-out next-char accuracy beats the 45% floor**, then runs the whole pipeline (train + generate + draft) twice and **asserts byte-identical output**
17. Runs `judge` over every real `.anaf` script in the repo and **asserts zero invalid lines** (the static syntax gate)
18. Trains a **1.05M-parameter network** on Iris, saves it in Brain v5 `f32`/`q8`/`q4`, reloads each and **asserts the file-size ratios and prediction drift** (quantization round-trip gate)
19. Exports the **brain shard** (`anaf_qa.w5`, v5 q8) with the site and **asserts the magic header**, that the chat references the shard, and that `site.js` contains the v5 parser
20. Trains two XOR brains with different learning rates, **merges them** (`merge`), and **asserts the merged brain loads, predicts, and classifies**
21. Runs the **transformer** verification model and **asserts** the gradient check passes, the causal mask is bit-identical, training CE lands below the 5.545 uniform baseline, generation is bounded and deterministic, and the v5 f32/q8 round-trip loads (v0.14)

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
- [x] **v0.8** — `export_site`: the language builds the whole website — splash + onboarding deck, AI + language info pages (self-described from the engine's real state and command registry), and an AnnitaPlug-style live chat page with the trained word model baked in; shared light/dark design system + runtime; fail-closed preconditions; CI gate.
- [x] **v0.9 (part 1)** — Generation, the first pen: `train_chars` + `generate Africa` + `score_chars` over a fixed 64-character alphabet; trained on the repo's own `.anaf` source; held-out top-1 next-char accuracy ~49% (uniform baseline 1.6%); seeded deterministic sampling with temperature, top-k and repetition penalty; CI accuracy floor + byte-identical determinism diff.
- [x] **v0.10** — Generation, the right way (shipped v0.9 part 2): softmax + cross-entropy head (`init ... ce`, brain format v4), linear lr decay, the static syntax `judge`, and validity-gated `draft Africa` (best-of-K candidates, per-line verdicts, comment-spam-proof ranking). CI judge gate over every real script.
- [x] **v0.10.1** — Website round: site/app/language branding unified under **anaf** (engine keyword `Africa` and CLI console kept for compatibility, documented on the language page); new `docs.html` hub + four legal pages (privacy/terms/license/credits) linked from the nav drawer; wide fluid layout (1280px) + Annita-app-style mobile handling (safe-area, dvh, drawer nav); chat de-scored per owner decision — no suggestion chips, no confidence bars (clean Claude/ChatGPT-style bubbles; the model's honest floor is unchanged); richer AI + language content (report card, how-it-thinks, name/reliability/persistence sections). Corpus-refreshed gen model: top-1 **58.20%**, perplexity **5.0** (uniform = 64).
- [x] **v0.10.2** — Depth everywhere + wide AI + CI truth: every page expanded (history, numbers-explained, anaf-vs-cloud comparison, roadmap, command families, walkthroughs, error gallery, brain anatomy, site-build pipeline, troubleshooting, glossary, contributing, privacy verification, acceptable use, why-GPLv3, reproducibility credits, chat "About this brain" panel); chat spreads to the full 1280px wrap on wide devices; CI `on:` covers main + `dev/**` pushes and main PRs.
- [x] **v0.11** — **Brain v5 + the million-parameter ceiling**: limits raised (MAX_DIM 64→512, layers 4→7 hidden, tensors 16,384, corpus 262,144 chars) for ~2.4M-parameter models in ~30 MB of static virtual memory; **Brain v5 format** — portable explicit little-endian layout with **quantized storage** (`quant=f32|q8|q4`, per-group scales; 1M-param bench: f32 4.2 MB → q8 1.19 MB → q4 668 KB, prediction drift ≤ 0.0003); legacy v4 files still load; `-Werror` CI compile; 1M-parameter bench gate (`africa/models/bench/scale_1m.anaf`, trains end-to-end in ~26 s on a laptop).
- [x] **v0.12** — **Sharded brain runtime**: `export_site shard="anaf_qa.w5"` writes the live brain next to the pages as a v5 q8 file, and the chat fetches + parses + dequantizes it client-side (weights swapped at runtime; baked brain stays as the offline fallback). Same format, same loader machinery, at any model size — the path to serving 1M–100M parameter shards with zero server. Deliberately deferred: GRU cells, sandboxed draft execution, WebGPU (documented rationale in CHANGELOG).
- [x] **v0.12.1** — **The 1M-parameter brain goes live on the website**: the AI page gains a numeric playground — four measurements in, the browser fetches `anaf_iris.w5` (v5 q4, 668 KB) and classifies the iris species. Deep ReLU net ([4→512→512→512→512→3], 100 epochs) converges where deep sigmoid vanished-gradient; quantization round-trip is prediction-identical.
- [x] **v0.12.2** — **The smarter brain**: knowledge base v2 — 62→**103 words**, 14→**28 answers** (Liberian counties, languages, Nile, Lake Piso, Providence Island, exports), chat net [62→48→14] → [103→96→28] (21,916 params), held-out evaluation 10 → **22/22**.
- [x] **v0.13** — **The bridges**: native `merge "A" + "B" -> "C" [ratio=F]` (model soup — two v5 brains blended element-wise, dequantize-blend-save, merged brain goes live) and `tools/distill_pipeline.py` (local open-model teacher → JSONL training pairs, resume support). The open-weight converter (Qwen/SmolLM → anaf) is deferred to v0.14 — without an attention operator in the engine, converted transformer weights cannot run.
- [x] **v0.14** — **The smarter brain, part 2: causal transformer engine + Pan-African knowledge**. A byte-level decoder-only transformer in pure C (token+positional embeddings, pre-norm RMSNorm, causal self-attention Q/K/V/W_o, GELU FFN, weight-tied LM head) with full analytical cross-entropy backpropagation; `gradcheck Transformer` (finite-difference backward verification) and `check_causal Transformer` (causal-mask invariance) as first-class gates; v5 `save`/`load`/`merge` for transformer weights (the structure the open-weight converter will target). Pan-African knowledge base v3: 103→**148 words**, 28→**52 answers** (AU/ECOWAS/EAC/SADC, capitals, landmarks, greetings across nine African languages), held-out 22 → **43/43**. Website repositioned: *"Built in Liberia for all of Africa — and low-resource hardware everywhere."*
- [ ] **v0.15** — GRU-style gated cells, mini-batching, sandboxed draft execution; drafts that are *executed* before being shown; token-by-token answer generation in the chat (honesty floor stays); the open-weight converter (Qwen/SmolLM → anaf) now that the attention operator exists.
- [ ] **v0.16** — Transpiler mode (`anaf build script.anaf`) producing standalone native binaries.
- [ ] **v0.17** — Self-hosting: rewrite the interpreter in annita_africa itself.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Short version: standard C only, no dynamic allocation, bounds-check everything, keep CI green.

## License

Licensed under the **GNU General Public License v3.0** — ensuring annita_africa and Africa remain free and open-source forever. See [LICENSE](LICENSE).
