# annita_africa Language Specification

**Version:** 0.2 · **File extension:** `.anaf` · **Reference implementation:** `lang/src/anaf.c` · **Status:** Stable

## 1. Design Principles

1. **One command per line.** No blocks, no semicolons, no nesting. A statement never spans multiple lines.
2. **Two value kinds only:** numbers and flat tensors. No strings (except filenames in `save`/`load`), no objects, no pointers.
3. **Static arena memory.** Every limit is fixed at compile time; nothing is allocated or freed at runtime.
4. **Fail fast.** The first error prints `[anaf Error][Line N] <message>` to stderr and exits with code 1. The interpreter never continues after an error.
5. **Standard C only.** The reference implementation uses `stdio.h`, `stdlib.h`, `string.h`, `math.h`, and `ctype.h` — nothing else.

## 2. Lexical Structure

- **Comments:** `//` runs to the end of the line. Allowed anywhere, including after a command.
- **Numbers:** any token fully consumed by `strtod` (e.g. `3`, `-1.5`, `2e-3`, `.5`). Partial matches like `12abc` are rejected.
- **Identifiers:** begin with a letter or `_`, continue with letters, digits, or `_`. Maximum 63 characters (longer names are truncated).
- **Tensors:** `[n1, n2, n3, ...]` — comma-separated numbers, maximum 1024 elements.
- **Strings:** double-quoted; valid only as the argument of `save` / `load`.
- **Lines:** maximum 511 characters plus newline. Longer lines are split and will produce errors.
- Case-sensitive. `Africa` is a literal keyword in the engine commands.

## 3. Commands

### 3.1 `init Africa [in -> hid -> out]`

Resets and allocates Africa's network: `in` inputs, one hidden layer of `hid` sigmoid neurons, `out` sigmoid outputs. All weights are randomized uniformly in `[-1, 1]` from a fixed seed (`srand(42)`), making every run reproducible.

- Limits: `1 <= in <= 32`, `1 <= hid <= 32`, `1 <= out <= 16`.
- Re-initializing discards any previously trained weights.

### 3.2 `data <name> = <tensor>` and `let <name> = <number | tensor>`

Binds a name to a tensor or scalar in the variable arena (maximum 64 variables). Re-binding an existing name overwrites it. `data` and `let` are exact synonyms.

### 3.3 `train Africa(<X>, <Y>) epochs=<N> lr=<F>`

Trains Africa on dataset tensors `X` (inputs) and `Y` (targets).

- `X.length` must be divisible by `in`; `Y.length` must be divisible by `out`; the sample counts must match. Rows are flat-packed: sample *s* of X occupies `X[s*in .. s*in+in-1]`.
- Runs `N` epochs (N >= 1) of online gradient descent (one weight update per sample), minimizing MSE with sigmoid activation. See `africa/docs/ARCHITECTURE.md` for the mathematics.
- `lr` must be greater than 0. Progress (epoch loss) is printed every `N/10` epochs and at the final epoch.
- Both dataset names must already exist.

### 3.4 `predict Africa([v1, ...]) -> <name>`

Runs a forward pass on the input tensor and binds the result (a tensor of `out` values in `(0, 1)`) to `<name>`. The input length must equal `in`. Africa must be initialized (or a brain loaded) first.

### 3.5 `speak <name>`

Prints the variable: a scalar as `%.4f`, a tensor as `[a, b, c]`. Output is prefixed with `[Africa -> name] `.

### 3.6 `save Africa "<file>"`

Writes Africa's complete brain (raw struct dump, ~12.7 KB) to `<file>` in binary. Requires an initialized brain.

### 3.7 `load Africa "<file>"`

Reads a brain file and replaces the current Africa. The file is **validated before being trusted**: it must contain the `initialized` flag and dimension values within the static limits. On success, prints the loaded topology.

### 3.8 `load_csv <X>, <Y> "<file>" <num_input_cols>`

Reads a plain numeric CSV file and binds two tensors:

- The first `<num_input_cols>` columns of each row are flat-packed into `<X>` (inputs).
- The remaining columns are flat-packed into `<Y>` (targets).

Rules:

- Blank lines are skipped.
- If the **first non-empty row** contains non-numeric fields, it is treated as a **header** and skipped (e.g. `sepal_length,sepal_width,...`).
- Every data row must have the same column count as the first data row.
- Every field must pass strict number parsing; otherwise loading fails and the offending CSV line is reported.
- At least one target column is required (`num_input_cols` < total columns).
- Limits: max 64 columns per row; results must fit within `MAX_TENSOR` (1024 elements each).
- Both names are created (or overwritten) in the variable arena.

Example — Fisher Iris with one-hot-encoded targets, 150 samples:

```text
init Africa [4 -> 8 -> 3]
load_csv inputs, targets "africa/datasets/iris_onehot.csv" 4
```

> **Note:** `.anaf` handles numbers only. Categorical labels (e.g. species names) must be encoded numerically before loading — one-hot encoding is the standard approach for classification targets. See `africa/datasets/README.md`.

## 4. Static Memory Limits

| Constant    | Value | Meaning                              |
| :---------- | :---- | :----------------------------------- |
| `MAX_VARS`  | 64    | named variables                      |
| `MAX_NAME`  | 64    | name buffer (63 chars + NUL)         |
| `MAX_TENSOR`| 1024  | elements per tensor                  |
| `MAX_IN`    | 32    | input neurons                        |
| `MAX_HID`   | 32    | hidden neurons                       |
| `MAX_OUT`   | 16    | output neurons                       |
| `MAX_LINE`  | 512   | source line buffer                   |
| `MAX_CSV_COLS` | 64 | columns per CSV row                  |

The interpreter's total memory is fixed at compile time (~0.55 MB of static data, dominated by the 64-variable arena). No allocator is ever invoked at runtime.

## 5. Error Handling

All errors go to stderr as `[anaf Error][Line N] <message>` (N = 1-based source line) and exit with code 1. Detected conditions include:

- unknown command
- malformed `init` topology or out-of-range dimensions
- missing `=`, empty identifier, or missing value in an assignment
- non-numeric tensor element or invalid tensor syntax
- tensor element limit or variable limit exceeded
- dimension or sample-count mismatch between datasets and network
- invalid `epochs` or `lr`
- `predict` input size mismatch
- missing or unclosed quotes in `save` / `load`
- file that cannot be opened, corrupted/truncated brain file, or invalid brain dimensions
- `load_csv`: unopenable CSV file, non-numeric fields, inconsistent column counts, more than 64 columns per row, no target columns, empty CSV, or static tensor limit exceeded

## 6. Security Invariants

These invariants are the language's security model. Contributions that break them will be rejected.

1. **No dynamic allocation.** All memory is pre-allocated; no allocator is invoked at runtime.
2. **Bounds-checked writes.** Every tensor element, name copy, and network index is range-checked against the constants above.
3. **Strict number parsing.** Tokens must be fully consumed by `strtod`; partial matches are rejected.
4. **Untrusted files are validated.** `load` checks every field of a brain file against static limits before use; `load_csv` strictly validates every CSV field and enforces column, row, and tensor limits against untrusted data files.
5. **No network, no process spawning, no arbitrary file access.** The only filesystem operations are reading the script given on the command line and the explicit `save` / `load` targets.
6. **Deterministic.** With the fixed seed, the same script on the same platform produces byte-identical results.

## 7. Grammar (Informal BNF)

```text
program     ::= { statement }
statement   ::= init_stmt | data_stmt | let_stmt | train_stmt
              | predict_stmt | speak_stmt | save_stmt | load_stmt
              | load_csv_stmt
init_stmt   ::= "init" "Africa" "[" num "->" num "->" num "]"
data_stmt   ::= "data" IDENT "=" tensor
let_stmt    ::= "let" IDENT "=" (tensor | num)
train_stmt  ::= "train" "Africa" "(" IDENT "," IDENT ")"
                "epochs=" num "lr=" num
predict_stmt::= "predict" "Africa" "(" tensor ")" "->" IDENT
speak_stmt  ::= "speak" IDENT
save_stmt   ::= "save" "Africa" STRING
load_stmt   ::= "load" "Africa" STRING
load_csv_stmt ::= "load_csv" IDENT "," IDENT STRING num
tensor      ::= "[" [ num { "," num } ] "]"
```

Whitespace is insignificant except as a separator. A `//` comment may follow any statement or occupy a line by itself.
