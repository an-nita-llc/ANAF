# annita_africa Language Specification

**Version:** 0.11 · **File extension:** `.anaf` · **Reference implementation:** `lang/src/anaf.c` · **Status:** Stable

## 1. Design Principles

1. **One command per line.** No blocks, no semicolons, no nesting. A statement never spans multiple lines.
2. **Two value kinds only:** numbers and flat tensors. No strings (except filenames in `save` / `load` / `stream` / `load_csv`), no objects, no pointers.
3. **Static arena memory.** Every limit — including stream step counts — is fixed at compile time; nothing is allocated or freed at runtime.
4. **Fail fast.** The first error prints `[anaf Error][Line N] <message>` to stderr and exits with code 1. The interpreter never continues after an error.
5. **Standard C only.** The reference implementation uses `stdio.h`, `stdlib.h`, `string.h`, `math.h`, and `ctype.h` — nothing else.

## 2. Lexical Structure

- **Comments:** `//` runs to the end of the line — except inside double-quoted strings, so URLs like `https://...` in quoted option values are protected. Allowed anywhere, including after a command.
- **Numbers:** any token fully consumed by `strtod` (e.g. `3`, `-1.5`, `2e-3`, `.5`). Partial matches like `12abc` are rejected.
- **Identifiers:** begin with a letter or `_`, continue with letters, digits, or `_`. Maximum 63 characters (longer names are truncated).
- **Tensors:** `[n1, n2, n3, ...]` — comma-separated numbers, maximum 16,384 elements.
- **Strings:** double-quoted; valid only as arguments of `save`, `load`, `stream`, and `load_csv`.
- **Lines:** maximum 511 characters plus newline. Longer lines are split and will produce errors.
- Case-sensitive. `Africa` is a literal keyword in the engine commands.

## 3. Commands

### 3.1 `init Africa [d0 -> d1 -> ... -> dK] [sigmoid | relu | tanh] [ce]`

Resets and allocates Africa's network. The topology lists layer sizes: `d0` inputs, `d1 .. d(K-1)` hidden layers, `dK` outputs.

- 2 to 9 dimensions (i.e. up to **8 weight matrices / 7 hidden layers**); each dimension 1..512 neurons.
- The optional activation keyword applies to **hidden layers**; the output layer is sigmoid by default (predictions live in `(0, 1)`). Default: `sigmoid`.
- The optional **`ce`** keyword (v0.10) selects the **softmax cross-entropy head**: the output layer becomes a probability distribution (softmax) and training uses cross-entropy instead of MSE — required for the character-model commands (`train_chars`/`generate`/`score_chars`/`draft`). Keywords may appear in any order, at most one activation and one `ce`; duplicates are rejected.
- Weights are deterministic: seed 42, uniform `[-1, 1]` scaled by `1/sqrt(fan_in)` (He-style `sqrt(2/fan_in)` for relu); recurrent weights at half that scale; biases start at zero.
- The network always carries a recurrent (Elman) state vector of `d1` doubles, ready for `stateful` commands.
- Re-initializing discards any previously trained weights and state.

### 3.2 `data <name> = <tensor>` and `let <name> = <number | tensor>`

Binds a name to a tensor or scalar in the variable arena (maximum 64 variables). Re-binding an existing name overwrites it. `data` and `let` are exact synonyms.

### 3.3 `train Africa(<X>, <Y>) epochs=<N> lr=<F> [stateful]`

Trains Africa on dataset tensors `X` (inputs) and `Y` (targets) with online gradient descent (one weight update per sample), minimizing MSE.

- `X.length` must be divisible by `d0`; `Y.length` must equal `samples * dK`. Rows are flat-packed: sample *s* of X occupies `X[s*d0 .. s*d0+d0-1]`.
- `N >= 1`, `F > 0`. Progress (epoch loss) prints every `N/10` epochs and at the final epoch.
- **`stateful`** treats the rows as one sequence in file order: the recurrent state carries across samples and is reset at the start of every epoch. Requires at least one hidden layer.
- Hidden-layer activation follows the `init` keyword; the gradient path for recurrent weights uses truncated backpropagation-through-time (see `africa/docs/ARCHITECTURE.md`).

### 3.4 `predict Africa([v1, ...]) -> <name> [stateful]`

Runs a forward pass on the input tensor and binds the result (a tensor of `dK` values in `(0, 1)`) to `<name>`. The input length must equal `d0`.

- **`stateful`** feeds the current recurrent state into the first hidden layer and advances the state with this step's hidden activation. Requires at least one hidden layer.
- Africa must be initialized (or a brain loaded) first.

### 3.5 `speak <name> [max=N]`

Prints the variable: a scalar as `%.4f`, a tensor as `[a, b, c]`. Output is prefixed with `[Africa -> name] `.

- **`max=N`** (`N >= 1`) caps the output budget: only the first `N` elements print; a truncated tensor ends with `, ...`. This is the language-level guard against verbose output.

### 3.6 `save Africa "<file>" [quant=f32 | q8 | q4]`

Writes the trained brain to `<file>` in **Brain v5 format** (v0.11): an explicit little-endian layout — no struct padding, portable across compilers, architectures and endianness. Requires an initialized brain. Modes: `f32` (default), `q8` (~3.5× smaller), `q4` (~6.3× smaller — see §7). Quantization is a storage format: `load` dequantizes into the double arena.

### 3.7 `load Africa "<file>"`

Reads a brain file and replaces the current Africa. The file is **validated before being trusted**: magic header, format version, `initialized` flag, every dimension/activation field within spec, **exact file size** (no trailing bytes), and **every persisted double in the used regions** (weights, biases, recurrent weights, state) must be finite and plausibly small — corrupted files are rejected before they can poison training. Files from v0.1/v0.2 are rejected with a clear migration message (retrain and re-save). On success, prints the loaded topology.

### 3.8 `load_csv <X>, <Y> "<file>" <num_input_cols>`

Reads a plain numeric CSV file and binds two tensors:

- The first `<num_input_cols>` columns of each row are flat-packed into `<X>` (inputs).
- The remaining columns are flat-packed into `<Y>` (targets).

Rules:

- Blank lines are skipped.
- If the **first non-empty row** contains non-numeric fields, it is treated as a **header** and skipped.
- Every data row must have the same column count as the first data row.
- Every field must pass strict number parsing; otherwise loading fails and the offending CSV line is reported.
- At least one target column is required (`num_input_cols` < total columns).
- `num_input_cols` must parse as a complete integer — trailing text like `2junk` is rejected, never silently truncated.
- Limits: max 96 columns per row; results must fit within `MAX_TENSOR` (4096 elements each).

> **Note:** `.anaf` handles numbers only. Categorical labels (e.g. species names) must be encoded numerically before loading — one-hot encoding is the standard approach. See `africa/datasets/README.md`.

### 3.9 `stream Africa "<file>" [steps=N] [lr=F] [learn]`

Streams a file through Africa's fixed-size recurrent state in **O(1) RAM**: the file is consumed through a 4 KB rolling buffer and the state is a constant-size vector, regardless of file size or step count.

- One byte per step, normalized to `[0, 1]`. Requires exactly one input (`init Africa [1 -> ...]`) and at least one hidden layer.
- `steps=N` (default 1,000,000; hard cap 100,000,000): maximum prediction steps. Streaming ends early at end-of-file.
- `lr=F` (default 0.05): learning rate, used only with `learn`.
- **`learn`** trains next-step prediction with truncated backpropagation-through-time at every step (requires exactly one output). Without `learn`, the command is a read-only forward pass.
- Progress prints every `steps/10`; completion prints the step count and (for `learn`) the recent loss as an exponential moving average, with the uniform-byte baseline (0.0840) for comparison.

### 3.10 `reset Africa`

Zeros the recurrent state vector. Use to start a fresh context session without re-initializing the network.

### 3.11 `export_web "<file>" title="..." [options...]`

Generates a **single self-contained HTML page** with Africa's current (trained) weights baked in, plus a live playground that runs inference **in the visitor's browser** — no server, no dependencies, no network calls. Host the file anywhere (e.g. GitHub Pages from `docs/`).

- Options (all quoted `key="value"`; values may contain spaces, including URLs):
  - `title` — **required**; page heading and `<title>`
  - `tagline` — subtitle under the heading
  - `theme` — `midnight` (default), `daylight`, `emerald`, or `sunset` (aliases: `dark` → midnight, `light` → daylight); every page carries a user-facing theme cycle toggle (persisted via `localStorage`)
  - `layout` — `card` (default: input form + result) or `chat` (conversation UI: bubbles, turn-by-turn input, in-browser recurrent memory, session reset). `chat` requires at least one hidden layer — unless a vocabulary is loaded (see Word Q&A mode below).
  - `accent` — custom accent color, strict `#rrggbb` hex (validated; the only free-form value allowed near the stylesheet)
  - `button` — playground button label (default `Ask Africa`; card layout only)
  - `link` / `link_text` — optional footer hyperlink
  - `labels` — comma-separated output labels (e.g. `setosa,versicolor,virginica`); missing labels fall back to `Output 1..N`
  - `input_labels` — comma-separated input-field labels; missing labels fall back to `Input 1..N`
- The output folder must already exist.
- The page embeds the topology, the weights (10-decimal precision), and a small generated JavaScript forward pass. In `card` layout, inference is stateless feed-forward. In `chat` layout the recurrent weights (`w_hh`) are exported too, so the conversation carries Africa's state across turns **in the visitor's browser** — a real stateful conversation with no server.
- **Word Q&A mode (v0.7):** if `load_vocab` was called before export, the page becomes a question-answering chat instead: the vocabulary words and answer texts are embedded, and a generated JavaScript tokenizer maps typed words to multi-hot inputs. Answers are scored by the same forward pass; below a 30% confidence floor the fallback answer (last vocabulary entry) is shown instead of guessing; zero-known-word questions get a hint. QA mode requires `layout="chat"`.
- **Security:** every script-supplied string is HTML-escaped before it reaches the page. Labels must pass a strict whitelist (letters, digits, spaces, and `. - ( ) / + % :` only); `accent` must be a strict `#rrggbb` hex. Q&A answer texts are escaped twice: `js_escape` for the JavaScript literal (quotes, backslash, and `\uXXXX` for `< > &`) and runtime HTML escaping before rendering. Anything else is rejected at parse time. The generated page has no injection path from script content.

### 3.12 `chat Africa`

Starts an **interactive conversation** on stdin/stdout: each line the user types is parsed as a tensor (`1, 2, 3` or `[1, 2, 3]`), a stateful forward pass runs, and Africa's response is printed. The recurrent state carries across turns — the conversation has memory. Ends on `quit`, `exit`, or end-of-input (Ctrl+Z / Ctrl+D).

- Requires an initialized (or loaded) brain with at least one hidden layer.
- Input errors inside the loop are reported and the conversation continues — the one place fail-fast is deliberately relaxed for user experience.
- Run `reset Africa` before chatting for a fresh memory.

### 3.13 `load_vocab "<file>"`

Loads the word/answer tables used by `qa Africa` (v0.6 word Q&A). Plain-text file with two sections; `#` comments and blank lines are allowed:

```text
[words]
0 what
1 is
[answers]
0 monrovia is the capital of liberia
```

- Ids must be **contiguous from 0** within each section.
- Vocabulary words: letters only (`a-z`, case-insensitive; lowercased on load), max 23 characters, fewer than 64 words.
- Answers: free text up to 159 characters, fewer than 16 answers.
- On success prints `[anaf] loaded vocabulary: W words, A answers`.

### 3.14 `qa Africa`

Interactive **word-level question answering** (v0.6):

1. Each typed question is tokenized into maximal letter runs, lowercased, and looked up in the loaded vocabulary — unknown words are ignored.
2. Known words form a **multi-hot bag-of-words** input vector. A question with zero known words gets a canned hint instead of a network call.
3. A stateless forward pass scores every answer; the best is printed with its confidence percentage.
4. **Confidence floor:** if the best score is below 30%, Africa prints the fallback answer instead of guessing — by convention the **last** answer in the vocabulary is the fallback (enforced by `tools/build_qa_dataset.ps1`).
5. Ends on `quit`, `exit`, or end-of-input.

Requirements: a trained (or loaded) brain whose input dimension equals the vocabulary size and whose output dimension equals the answer count. Tooling: `tools/build_qa_dataset.ps1` generates the vocab + training CSV from a knowledge base; `tools/test_qa.ps1` runs the held-out evaluation.

### 3.15 `export_site "<dir>" title="..." [options...]`

Generates a complete **multi-page static website** into an existing folder `<dir>` (v0.8). The engine never creates directories or spawns processes — the folder must already exist:

| File | Contents |
| :--- | :--- |
| `index.html` | Splash/loading screen, a 5-slide onboarding deck (remembered via `localStorage`, skip/back/next/swipe/keyboard), and a landing page with the engine's live stats |
| `ai.html` | The AI page: real topology, activation, parameter count, final loss, vocabulary size, answer count and brain file size — all read from the engine at export time — plus the report card, how-it-thinks, a "what anaf is not" honesty box |
| `language.html` | Rendered from the engine's own command registry (`COMMAND_TABLE`) and the real compile-time constants — the page cannot drift from the code |
| `chat.html` | Live chat: the trained word model (weights + vocabulary + answers) baked into a data block; the same QA semantics as `qa Africa` (0.30 floor, last-answer fallback, unknown-word hint). Output is clean answer bubbles — the confidence floor still applies inside the model, but no score is displayed (owner decision, v0.10.1) |
| `docs.html` | Documentation hub: getting started, page guide, full command reference (from the registry), the generative guide, the model zoo, dataset/tool licenses, and an FAQ |
| `privacy.html`, `terms.html`, `license.html`, `credits.html` | Legal pages: what the site does NOT collect (everything runs client-side), terms of use, the GPLv3 in human terms, and full dataset credits/licenses |
| `site.css` | Shared design system: light/dark themes, wide fluid layout (1280px wrap), safe-area + dvh mobile handling, reduced-motion support |
| `site.js` | Shared runtime: theme toggle, mobile nav, splash dismissal, onboarding controller, chat engine |

- **Options:** `title` (required), `tagline`, `link`, `link_text`. All values are length-checked (`copy_field`) and HTML-escaped; answer texts pass `js_escape`; only numbers reach the generated JavaScript.
- **Preconditions (fail closed):** a trained/loaded brain **and** a loaded vocabulary (`load_vocab`); the vocabulary must match the network dimensions exactly (same contract as `qa Africa`). Nothing is written before the checks pass.
- **Deterministic:** the same script and data produce a byte-identical site.

### 3.16 `train_chars "<corpus>" epochs=N lr=F`

Character-level **next-character training** (v0.9, CE head from v0.10) — Africa's generative step. The corpus is encoded into a static id arena (max 262,144 characters; fail-closed) and the recurrent network is trained with the same truncated-BPTT `train_step` used by `stateful` training: at every position the net predicts the next character as a 64-way one-hot target under **softmax cross-entropy** (loss in nats). State resets at the start of every epoch.

- **Alphabet:** the compile-time constant `GEN_CHARS` — 64 characters (space, newline, `a`–`z`, `0`–`9`, the keyword letters `A` and `F`, and 24 code punctuation marks). Ids 0..63 are identical on every platform and for every corpus, so char-trained brains need no vocabulary file and generation is always decodable. Including `A`/`F` lets generated text spell `Africa`, so drafts can be runnable, not just code-shaped. Other uppercase folds to lowercase, tabs fold to space, and any character outside the table folds to space — honest, documented limits of the 64-neuron budget.
- **Model:** must be `init Africa [64 -> H -> 64] ce` (the fixed alphabet on both ends, at least one hidden layer for context, **softmax CE head**); anything else fails closed with the fix in the error message.
- **Learning-rate decay:** `lr` decays linearly to 10% of its starting value over the run (deterministic schedule).
- **Options are strict** (v0.7.1 standard): `epochs` a positive integer (≤ 1,000,000), `lr` a positive float, trailing garbage rejected.

### 3.17 `generate Africa length=N [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt="..."]`

Seeded **autoregressive sampling** (v0.9; direct softmax from v0.10):

1. The CE head's softmax scores are converted to log-probabilities and rescaled by temperature (`log(p)/T`; default T = 1.0, lower = sharper).
2. The character just emitted is penalized (`repeat_penalty`, default 1.5) so small models do not collapse into "the the the" loops; 0 disables.
3. Optional `top_k` keeps only the K highest log-probs (default 0 = off).
4. Softmax + the engine's xorshift32 PRNG picks the next character; the chosen character is fed back.

- `length` 1..4096 (default 128); `seed` default 42; `prompt` (optional, ≤ 255 chars, quoted) warms the state before sampling — note `//` inside a prompt is a comment (line-level comment stripping applies).
- **Deterministic:** the same script, seed and brain produce byte-identical output (IEEE-754 libm ULP drift on `log`/`exp` aside).
- Same model preconditions as `train_chars` (64/64 alphabet + hidden layer); unknown options and out-of-range values fail closed.

### 3.18 `score_chars "<file>"`

Honest evaluation (v0.9; CE metrics from v0.10): scores the file as one sequence from a cold state and reports **top-1 next-character accuracy** (uniform baseline = 1.56%), **mean cross-entropy** (nats) and **perplexity** (`exp(mean CE)`; uniform = 64) over every position. Same model preconditions as `train_chars`.

### 3.19 `judge "<file>"`

**Static syntax audit** (v0.10): parses every line of a `.anaf` file as grammar — command names, argument shapes, strict numbers, quote balance — and reports each invalid line plus the valid rate. It **never executes anything** and enforces the documented grammar (SPEC), intentionally stricter than the engine's most lenient parses: for gating generated drafts, "will this run?" must be answered safely. Option *semantics* (valid theme names, per-command key sets, preconditions like a loaded vocabulary) are the commands' job; `judge` checks syntax shape. Exit code is 0 for a successful audit (the report carries the verdict); an unopenable file fails closed.

### 3.20 `draft Africa lines=N [best_of=K] [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt="..."]`

**Validity-gated generation** (v0.10): samples K candidate programs (each up to N lines, stopping at line boundaries), runs every line through the static judge, and prints the best candidate with per-line `ok`/`BAD` verdicts.

- Ranking: a candidate **with code lines always outranks** a comment-only one (comment spam cannot win the gate); among code candidates, the non-comment valid rate decides.
- Honest reporting: the summary separates total valid lines from **non-comment** valid lines, and an all-comment best candidate says so plainly.
- Candidate *k* uses `seed + k*7919` — the whole draft is deterministic per seed. `prompt` warms the state before sampling (same rules as `generate`).
- `lines` 1..64 (default 8), `best_of` 1..8 (default 4); same model preconditions as `train_chars`.

### 3.21 `merge "A" + "B" -> "C" [ratio=F]`

**Model soup** (v0.13): loads two v5 brains of identical topology, blends every weight/bias/recurrent value as `out = (1-r)×A + r×B` (element-wise, exact), and writes the result as a v5 f32 file. Both inputs are dequantized first (any quant mode works); the merged brain becomes the **live brain**, so `predict` works on it immediately.

- `ratio` ∈ [0, 1], default 0.5. `ratio=0` = pure A; `ratio=1` = pure B; `0.5` = uniform average.
- O(1) extra RAM: B streams block-by-block through the 2 MB scratch — no second brain arena is allocated.
- Both inputs must be v5 (legacy v4 → load and re-save first). Topology, activation, and `ce_head` must match exactly; anything else fails closed.
- Use cases: averaging two training runs (training-run ensembles), blending a general brain with a specialized one, and model-soup-style accuracy improvements.
- v0.14: `merge` also blends two **transformer** brains (v5 `model_type = 2`) element-wise after dequantizing; topology (`vocab`/`dim`/`layers`/`ctx`) must match.

### 3.22 `init Transformer [vocab=256, dim=…, layers=…, ctx=…]`

**Causal transformer language model** (v0.14): a byte-level (vocab = 256) decoder-only transformer. Token + learned positional embeddings, then `layers` pre-norm blocks — each: RMSNorm → causal self-attention (`Q·Kᵀ/√d`, strict causal mask, row-wise softmax, W_o, residual) → RMSNorm → 2-layer GELU FFN (hidden = 4·dim) → residual — then a final RMSNorm and a **weight-tied LM head** (logits = h @ Eᵀ). All weights and activations live in static arena memory; every loop is a fixed order, so runs are byte-identical across platforms.

- `vocab` must be 256 (byte-level); `dim` ∈ [8, 256]; `layers` ∈ [1, 4]; `ctx` ∈ [8, 128]. ffn hidden = 4·dim.
- Deterministic init from the engine's fixed xorshift stream (small uniform weights, gains at 1).

### 3.23 `train_lm Transformer("<corpus>") epochs=N lr=F`

**Next-token training** (v0.14): reads the corpus as raw bytes, splits it into `ctx`-sized chunks, and for each chunk runs a forward pass + full **analytical cross-entropy backpropagation** + one SGD step (global gradient-norm clip at 1.0, linear lr decay to 10% over the run). Reports first-epoch and final CE against the uniform baseline `ln(256) ≈ 5.545`.

### 3.24 `generate Transformer("<prompt>") max_tokens=N [temp=F] [seed=S] -> name`

**Autoregressive generation** (v0.14): samples bytes one at a time from the model's logits (temperature-scaled softmax, the engine's xorshift PRNG), stopping at the EOS newline or `max_tokens` (1..1024). Deterministic per `seed`. The full continuation (prompt + generated) is stored under `name` for `speak`.

### 3.25 `save Transformer "<file>" [quant=f32|q8]` / `load Transformer "<file>"`

**v5 serialization for transformers** (v0.14): writes the transformer in the v5 format with `model_type = 2` (header carries `vocab`/`dim`/`layers`/`ctx`; payload blocks use the same per-group quantization as MLP brains, `f32` or `q8`). `load` validates magic, version, model type, config, exact size, and finite weights. This is the structure the open-weight converter (Qwen/SmolLM → anaf) will target.

### 3.26 `check_causal Transformer` / `gradcheck Transformer`

**Correctness gates** (v0.14): `check_causal` verifies the causal mask — changing a future token leaves every earlier hidden state bit-identical. `gradcheck` verifies the analytical backward pass against central finite differences across all 11 weight tensors (torch-style rel+abs criterion) and fails loudly on any mismatch.

## 4. Static Memory Limits

| Constant    | Value   | Meaning                              |
| :---------- | :------ | :----------------------------------- |
| `MAX_VARS`  | 64      | named variables                      |
| `MAX_NAME`  | 64      | name buffer (63 chars + NUL)         |
| `MAX_TENSOR`| 32,768  | elements per tensor                  |
| `MAX_DIM`   | 512     | max neurons in any one layer         |
| `MAX_TRANS` | 8       | max weight matrices (up to 7 hidden layers) |
| `MAX_LINE`  | 512     | source line buffer                   |
| `MAX_CSV_COLS` | 512  | columns per CSV row                  |
| `MAX_WORD_LEN` | 24  | vocabulary word buffer               |
| `MAX_ANSWER_LEN` | 160 | Q&A answer text buffer            |
| `MAX_ANSWERS` | 64    | Q&A answers                          |
| `MAX_STREAM`| 100,000,000 | hard cap on streamed steps       |
| `GEN_CHARS` | 64    | fixed character alphabet (compile-time constant) |
| `MAX_GEN_CHARS` | 262,144 | corpus characters (static id arena) |
| `MAX_GEN_OUT` | 4,096 | generation output budget (characters) |
| `MAX_TD` (transformer) | 256 | transformer dim (v0.14) |
| `MAX_TL` (transformer) | 4 | transformer layers (v0.14) |
| `MAX_TCTX` (transformer) | 128 | transformer context window (v0.14) |
| `T_MAX_GEN` | 1,024 | transformer generation cap (v0.14) |

The interpreter's total memory is fixed at compile time (~30 MB of virtual address space at v0.11 limits for the MLP brain arena, plus the transformer statics at v0.14; untouched pages cost no physical RAM). No allocator is ever invoked at runtime. Practical ceiling: ~2.4M parameters in doubles for MLP brains; quantized v5 files cut that 4–16× on disk. Transformers cap at dim 256 / 4 layers / ctx 128 in v0.14 (the open-weight converter will raise these as needed).

## 5. Error Handling

All errors go to stderr as `[anaf Error][Line N] <message>` (N = 1-based source line) and exit with code 1. Detected conditions include:

- unknown command
- malformed `init` topology, out-of-range layer sizes, or unknown activation keyword
- missing `=`, empty identifier, or missing value in an assignment
- non-numeric tensor element or invalid tensor syntax
- tensor element limit or variable limit exceeded
- dimension or sample-count mismatch between datasets and network
- invalid `epochs`, `lr`, or unknown `train` options
- `stateful` train/predict without a hidden layer
- `predict` input size mismatch or unknown predict options
- `speak` with a missing name or invalid `max=` option
- `stream` with wrong input/output topology, invalid `steps`/`lr`, unknown options, empty file, or unopenable file
- `load_csv`: unopenable CSV file, non-numeric fields, inconsistent column counts, malformed column count (e.g. `1junk`), more than 96 columns per row, no target columns, empty CSV, or static tensor limit exceeded
- `save`/`load`: missing or unclosed quotes, unopenable files, truncated/corrupted brains, wrong magic/version, out-of-range brain fields, unexpected file size, or non-finite/out-of-range weights
- `export_web`: missing or unquoted `title`, unknown options, invalid theme/layout/accent, over-long values, unterminated quotes, labels failing the strict whitelist, `chat` layout without a hidden layer (unless in QA mode), a loaded vocabulary with a non-chat layout, or a non-existent output folder
- `chat`: brain not initialized, or no hidden layer for recurrent memory
- `load_vocab`: unopenable file, unknown section, invalid or non-contiguous ids, non-letter words, word/answer too long or too numerous, empty vocabulary
- `qa`: brain not trained, vocabulary not loaded, or vocabulary size mismatched against the network dimensions
- `export_site`: missing or unknown options, unquoted values, missing `title`, empty or over-long directory path, non-existent output folder, untrained brain, vocabulary not loaded, or vocabulary/network dimension mismatch
- `train_chars`: missing or unclosed quotes, invalid/out-of-range `epochs` or `lr`, garbage between options or trailing garbage, model not the 64-character alphabet with a hidden layer **and a CE head**, unopenable/empty/oversized corpus
- `generate`: unknown options, non-quoted or non-numeric values, out-of-range `length`/`temperature`/`top_k`/`repeat_penalty`/`seed`, trailing garbage in an option value, quoted value on a non-prompt option, or model preconditions unmet
- `score_chars`: missing or unclosed quotes, unopenable/empty/oversized file, or model preconditions unmet
- `judge`: missing or unclosed quotes, unopenable file, empty file
- `draft`: unknown options, unquoted/non-numeric values, out-of-range `lines`/`best_of`/`temperature`/`top_k`/`repeat_penalty`/`seed`, trailing garbage, quoted value on a non-prompt option, or model preconditions unmet

## 6. Security Invariants

These invariants are the language's security model. Contributions that break them will be rejected.

1. **No dynamic allocation.** All memory is pre-allocated; no allocator is invoked at runtime.
2. **Bounds-checked writes.** Every tensor element, name copy, network index, and layer size is range-checked against the constants above.
3. **Strict number parsing.** Tokens must be fully consumed by `strtod`; partial matches are rejected.
4. **Untrusted files are validated.** `load` checks magic, version, and every field of a brain file before use; `load_csv` strictly validates every CSV field and enforces column/row/tensor limits; `stream` enforces step caps and topology requirements.
5. **No network, no process spawning, no arbitrary file access.** The only filesystem operations are reading the script given on the command line and the explicit `save` / `load` / `stream` / `load_csv` targets.
6. **Deterministic.** The engine seeds its own xorshift32 PRNG (never libc `rand()`): the same script produces the same weights, losses, and predictions on every platform (IEEE-754 libm ULP drift aside).

## 7. Brain File Format (v5)

`save` writes a **portable, explicit little-endian layout** — no struct padding, no host-endian assumptions (the raw-struct caveat of v4 and older is retired):

```text
header (64 B): magic:u32 "ANAF" | version:u32 = 5 | quant:u8 | reserved:3
               initialized:i32 | activation:i32 | ce_head:i32 | n_dims:i32
               dims[9] x i32
per transition: weight block (dims[t] x dims[t+1], row-major) + biases f32
recurrent:      w_hh block (hd x hd) + state f32
```

- **Storage modes** (`quant=`): `f32` raw float32 values; `q8` symmetric int8 per 32-weight group with a float32 scale (~3.5× smaller than f32); `q4` symmetric 4-bit `[-7,7]`, two weights per byte, per-group float32 scale (~6.3× smaller). Quantization is a storage format — `load` dequantizes into the double arena, so downstream behavior is unchanged apart from measured quantization drift (1M-param bench: q8 ≤ 0.0001, q4 ≤ 0.0003 per prediction).
- `load` auto-detects v5 and **legacy v4** (raw host-endian struct dump) by the version field; v3 and older are rejected with a retrain-and-resave message. Every file is validated before trust: header fields, the **exact expected byte size computed from the header's own topology**, and a finiteness/range sweep of every dequantized value — corruption never reaches training or inference.
- v4's portability caveat (same compiler/architecture/endianness only) applied to v4 files themselves; v5 files are portable everywhere.

## 8. Grammar (Informal BNF)

```text
program     ::= { statement }
statement   ::= init_stmt | data_stmt | let_stmt | train_stmt
              | predict_stmt | speak_stmt | save_stmt | load_stmt
              | load_csv_stmt | stream_stmt | reset_stmt | export_stmt
              | chat_stmt | load_vocab_stmt | qa_stmt | site_stmt
              | train_chars_stmt | generate_stmt | score_chars_stmt
              | judge_stmt | draft_stmt
init_stmt   ::= "init" "Africa" "[" num { "->" num } "]" { "sigmoid" | "relu" | "tanh" | "ce" }
data_stmt   ::= "data" IDENT "=" tensor
let_stmt    ::= "let" IDENT "=" (tensor | num)
train_stmt  ::= "train" "Africa" "(" IDENT "," IDENT ")"
                "epochs=" num "lr=" num [ "stateful" ]
predict_stmt::= "predict" "Africa" "(" tensor ")" "->" IDENT [ "stateful" ]
speak_stmt  ::= "speak" IDENT [ "max=" num ]
save_stmt   ::= "save" "Africa" STRING
load_stmt   ::= "load" "Africa" STRING
load_csv_stmt ::= "load_csv" IDENT "," IDENT STRING num
stream_stmt ::= "stream" "Africa" STRING [ "steps=" num ] [ "lr=" num ] [ "learn" ]
reset_stmt  ::= "reset" "Africa"
export_stmt ::= "export_web" STRING "title=" STRING [ "tagline=" STRING ]
                [ "theme=" STRING ] [ "layout=" STRING ] [ "accent=" STRING ]
                [ "button=" STRING ] [ "link=" STRING ]
                [ "link_text=" STRING ] [ "labels=" STRING ]
                [ "input_labels=" STRING ]
chat_stmt   ::= "chat" "Africa"
load_vocab_stmt ::= "load_vocab" STRING
qa_stmt     ::= "qa" "Africa"
site_stmt   ::= "export_site" STRING "title=" STRING [ "tagline=" STRING ]
                [ "link=" STRING ] [ "link_text=" STRING ]
train_chars_stmt ::= "train_chars" STRING "epochs=" num "lr=" num
generate_stmt ::= "generate" "Africa" [ "length=" num ] [ "temperature=" num ]
                  [ "top_k=" num ] [ "repeat_penalty=" num ] [ "seed=" num ]
                  [ "prompt=" STRING ]
score_chars_stmt ::= "score_chars" STRING
judge_stmt    ::= "judge" STRING
draft_stmt    ::= "draft" "Africa" [ "lines=" num ] [ "best_of=" num ]
                  [ "temperature=" num ] [ "top_k=" num ] [ "repeat_penalty=" num ]
                  [ "seed=" num ] [ "prompt=" STRING ]
tensor      ::= "[" [ num { "," num } ] "]"
```

Whitespace is insignificant except as a separator. A `//` comment may follow any statement or occupy a line by itself.
