# annita_africa Language Specification

**Version:** 0.5 · **File extension:** `.anaf` · **Reference implementation:** `lang/src/anaf.c` · **Status:** Stable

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
- **Tensors:** `[n1, n2, n3, ...]` — comma-separated numbers, maximum 4096 elements.
- **Strings:** double-quoted; valid only as arguments of `save`, `load`, `stream`, and `load_csv`.
- **Lines:** maximum 511 characters plus newline. Longer lines are split and will produce errors.
- Case-sensitive. `Africa` is a literal keyword in the engine commands.

## 3. Commands

### 3.1 `init Africa [d0 -> d1 -> ... -> dK] [sigmoid | relu | tanh]`

Resets and allocates Africa's network. The topology lists layer sizes: `d0` inputs, `d1 .. d(K-1)` hidden layers, `dK` outputs.

- 2 to 6 dimensions (i.e. up to **4 hidden layers**); each dimension 1..64 neurons.
- The optional activation keyword applies to **hidden layers**; the output layer is always sigmoid (predictions live in `(0, 1)`). Default: `sigmoid`.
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

### 3.6 `save Africa "<file>"`

Writes Africa's complete brain (versioned struct dump, ~195 KB — see §7) to `<file>` in binary. Requires an initialized brain.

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

## 4. Static Memory Limits

| Constant    | Value   | Meaning                              |
| :---------- | :------ | :----------------------------------- |
| `MAX_VARS`  | 64      | named variables                      |
| `MAX_NAME`  | 64      | name buffer (63 chars + NUL)         |
| `MAX_TENSOR`| 4096    | elements per tensor                  |
| `MAX_DIM`   | 64      | max neurons in any one layer         |
| `MAX_TRANS` | 5       | max weight matrices (up to 4 hidden layers) |
| `MAX_LINE`  | 512     | source line buffer                   |
| `MAX_CSV_COLS` | 96   | columns per CSV row                  |
| `MAX_WORD_LEN` | 24  | vocabulary word buffer               |
| `MAX_ANSWER_LEN` | 160 | Q&A answer text buffer            |
| `MAX_ANSWERS` | 16    | Q&A answers                          |
| `MAX_STREAM`| 100,000,000 | hard cap on streamed steps       |

The interpreter's total memory is fixed at compile time (~2.2 MB of static data, dominated by the 64-variable arena; untouched pages cost no physical RAM). No allocator is ever invoked at runtime.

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

## 6. Security Invariants

These invariants are the language's security model. Contributions that break them will be rejected.

1. **No dynamic allocation.** All memory is pre-allocated; no allocator is invoked at runtime.
2. **Bounds-checked writes.** Every tensor element, name copy, network index, and layer size is range-checked against the constants above.
3. **Strict number parsing.** Tokens must be fully consumed by `strtod`; partial matches are rejected.
4. **Untrusted files are validated.** `load` checks magic, version, and every field of a brain file before use; `load_csv` strictly validates every CSV field and enforces column/row/tensor limits; `stream` enforces step caps and topology requirements.
5. **No network, no process spawning, no arbitrary file access.** The only filesystem operations are reading the script given on the command line and the explicit `save` / `load` / `stream` / `load_csv` targets.
6. **Deterministic.** The engine seeds its own xorshift32 PRNG (never libc `rand()`): the same script produces the same weights, losses, and predictions on every platform (IEEE-754 libm ULP drift aside).

## 7. Brain File Format (v3)

`save` writes the `AfricaBrain` struct verbatim (~195 KB, fixed arena dump):

```text
[magic:u32 "ANAF"][version:i32 = 3][initialized:i32][activation:i32]
[n_dims:i32][dims:6 x i32]
[w:5 x 64 x 64 doubles][b:5 x 64 doubles]
[w_hh:64 x 64 doubles][state:64 doubles]
```

- `load` verifies magic, version, `initialized`, dimension ranges (1..64), and activation range before trusting the file.
- **Portability caveat:** a raw struct dump only round-trips on the same compiler, architecture, and endianness. A portable, byte-oriented format is a roadmap item.
- **Migration:** v0.1/v0.2 brain files are incompatible by design (the format is now versioned). Retraining and re-saving is the supported path; the loader reports the size mismatch explicitly.

## 8. Grammar (Informal BNF)

```text
program     ::= { statement }
statement   ::= init_stmt | data_stmt | let_stmt | train_stmt
              | predict_stmt | speak_stmt | save_stmt | load_stmt
              | load_csv_stmt | stream_stmt | reset_stmt | export_stmt
              | chat_stmt | load_vocab_stmt | qa_stmt
init_stmt   ::= "init" "Africa" "[" num { "->" num } "]" [ "sigmoid" | "relu" | "tanh" ]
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
tensor      ::= "[" [ num { "," num } ] "]"
```

Whitespace is insignificant except as a separator. A `//` comment may follow any statement or occupy a line by itself.
