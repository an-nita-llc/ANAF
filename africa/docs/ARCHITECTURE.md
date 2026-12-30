# Africa Neural Engine — Architecture

**Version:** 0.3 · **Runs on:** the `lang/` runtime, invoked from `.anaf` scripts · **Companion doc:** `lang/docs/SPEC.md`

## 1. Topology

Africa v0.3 is a fully-connected **multi-layer** perceptron with an optional recurrent path:

```text
inputs (d0) --w[0]--> hidden-1 (d1) --w[1]--> hidden-2 (d2) ... --w[K-1]--> outputs (dK)
                +b[0]   +activation        +b[1]  +activation          +b[K-1]  sigmoid
                  ^            |
                  |            |  w_hh (recurrent, Elman)
                  +------------+
```

- Up to **4 hidden layers**, up to **64 neurons per layer** (`MAX_TRANS = 5`, `MAX_DIM = 64`).
- Hidden layers use the configured activation (`sigmoid` default, `relu`, `tanh`); the output layer is **always sigmoid**, so predictions live in `(0, 1)` and read as confidences.
- The recurrent (Elman) path feeds the previous activation of **hidden layer 1** back onto itself via `w_hh`. The state vector `state` holds exactly those activations — a fixed `d1` doubles, no matter how long the sequence.

Maximum static brain: 5×64×64 + 64×64 weights + biases + state ≈ **195 KB**, fixed at compile time. The XOR model (2→4→1) actually uses 29 weights + 5 biases = 27 parameters.

## 2. Activations

| Activation | `act(z)` | Derivative from post-activation value `a` |
| :--- | :--- | :--- |
| sigmoid (default) | `1 / (1 + e^-z)`, clamped at `z = ±45` | `a (1 - a)` |
| relu | `max(0, z)` | `1` if `a > 0` else `0` |
| tanh | `(e^z - e^-z) / (e^z + e^-z)` | `1 - a²` |

All three derivatives are expressible from the post-activation value alone, so the engine stores no pre-activations.

> **Dying ReLU warning (learned the hard way, twice):** with unnormalized inputs, `lr = 0.2` collapsed a `[4 -> 8 -> 4 -> 3]` relu net on Iris to the mean-prediction floor (loss frozen at 0.3276) — hidden units died and gradients stopped. Later, a different-but-equally-valid random initialization stranded the same narrow configuration in a partial-collapse basin on another platform (loss stuck ~0.68). The robust fix is structural, not seed-lottery: **wide layers** (the shipped model uses `[4 -> 16 -> 8 -> 3]`), a **gentle lr** (0.03), and enough epochs. Keep relu learning rates conservative, or normalize your data.

## 3. Forward Pass

For input `x`, layer by layer (`t` = transition index):

```text
a[0] = x
a[t+1] = act_t( w[t]ᵀ a[t] + b[t] )        (hidden layers)
y      = sigmoid( w[K-1]ᵀ a[K-1] + b[K-1] ) (output layer)
```

In `stateful` mode, transition 0 additionally receives `w_hhᵀ · state`:

```text
z_h1 = w[0]ᵀ x + b[0] + w_hhᵀ · state      →  a[1] = act(z_h1)
```

## 4. Loss and Backpropagation

**Loss** — mean squared error per sample: `L(x, t) = Σ_k (t_k − y_k)²`. Epoch loss = mean over samples.

**Multi-layer chain rule** — with `δ[K]` the output deltas:

```text
δ[K]   = (t − y) ⊙ sigmoid′(y)
δ[t]   = ( w[t+1] δ[t+1] ) ⊙ act′(a[t])      for hidden layers t = K-1 .. 1
```

**Recurrent path (truncated BPTT through time, 1 step)** — for hidden layer 1 in `stateful` mode, the delta gains the contribution from the previous step's hidden delta (`carry`):

```text
δ[1]  += ( w_hhᵀ · carry )  ⊙ act′(a[1])
```

**Updates** (learning rate `η` = `lr`), all computed from the current forward pass before any weight is touched:

```text
w[t]  += η · δ[t+1] a[t]ᵀ        b[t] += η · δ[t+1]
w_hh  += η · δ[1]   stateᵀ       (state = pre-step activation)
```

Then the context advances: `state ← a[1]` and `carry ← δ[1]`.

`carry` is zeroed at the start of every sequence (each training epoch; each `stream` run). This is *truncated* BPTT: gradients flow one step back through time. Full multi-step BPTT is a roadmap item.

## 5. Training Modes

- **Stateless** (default): each sample is independent; state is never read or written.
- **Stateful** (`train ... stateful`): rows are one sequence in file order; state carries across samples and resets at the start of each epoch.
- **Streaming** (`stream Africa`): the file itself is the sequence — one byte per step through a 4 KB rolling buffer. `learn` mode trains next-byte prediction with the same truncated-BPTT update at every step; read-only mode runs forward passes only.
- **Conversation** (`chat Africa`): drives the same stateful forward pass interactively from stdin — user input in, Africa's response out, state carried across turns. Malformed input is reported without ending the conversation.

Online (batch-size-1) gradient descent throughout. No mini-batching, momentum, or learning-rate decay in v0.3.

## 6. The "1M Context" Claim, Honestly

`stream Africa` processes **arbitrarily long inputs in constant RAM**: a 4 KB chunk buffer plus the fixed `d1`-double state vector. Verified: 1,000,000 steps from a 2.1 MB file in ~2.3 s on a standard CPU, memory flat.

What this is **not**: a lossless 1M-token window. The recurrent state *compresses* history — like a notepad you keep rewriting. Africa cannot quote byte #7 exactly after reading byte #999,999; it can only carry forward whatever the state preserves. For sequence *processing* at scale (filtering, scoring, next-step prediction over huge streams) the design is exact and O(1); for exact long-range recall you need attention, which is explicitly out of scope for this engine's philosophy.

## 7. Determinism and Initialization

`init` seeds the engine's **own xorshift32 PRNG** (never libc `rand()`) with 42: uniform `[-1, 1]` scaled by `1/sqrt(fan_in)` (He-style `sqrt(2/fan_in)` for relu), recurrent weights at half scale, biases zero. Because the generator is pure integer arithmetic, the same script produces the **same weight sequence on every platform** — Windows, Linux, and macOS alike. This is what makes the CI verification gates meaningful. Residual caveat: floating-point `exp`/`tanh`/`sqrt` can differ by ~1 ULP between libm implementations, which may drift long training trajectories slightly; CI gates therefore assert tolerance bands (e.g. dominant confidence ≥ 0.9), not exact values.

## 8. Persistence Format (v3)

`save` writes the `AfricaBrain` struct verbatim (~195 KB): magic `ANAF` (u32) + version (3) + topology + all weights + recurrent state. `load` validates magic, version, and every field against the static limits before replacing the live brain; anything else is rejected with a precise error (including an explicit migration message for v0.1/v0.2 files).

**Portability caveat:** raw struct dumps only round-trip on the same compiler, architecture, and endianness. A portable, byte-oriented format is a roadmap item.

## 9. Reference Runs (all deterministic, all verified)

| Model | Topology / activation | Data | Result |
| :--- | :--- | :--- | :--- |
| XOR | `[2 -> 4 -> 1]` sigmoid | 4 rows | loss 0.000262; predictions 0.0154 / 0.9840 / 0.9844 / 0.0176 |
| Iris | `[4 -> 8 -> 3]` sigmoid | 150 CSV rows | loss 0.0141; confidences 0.9965 / 1.0000 / 0.9998 |
| Iris deep | `[4 -> 16 -> 8 -> 3]` relu | 150 CSV rows | loss 0.0134; **all three test flowers at 1.0000** (lr 0.03, 10k epochs) |
| Stream (learn) | `[1 -> 32 -> 1]` sigmoid | `lang/src/anaf.c` (~64 KB) | 64,039 steps; EMA loss **0.0149** vs 0.0840 uniform baseline (numbers shift when the engine source itself changes — the demo streams the interpreter's own code) |
| Chat demo | `[1 -> 12 -> 1]` sigmoid | 64-step cyclic sine, stateful | loss 0.0016; interactive stdin conversation with cross-turn memory |
| Weather | `[1 -> 16 -> 1]` sigmoid | 365 real Monrovia day-pairs (Open-Meteo, CC-BY 4.0) | loss **0.0131** vs 0.0586 mean-prediction baseline — 4.5× better than chance on real African weather data |
| Stream (1M) | `[1 -> 32 -> 1]` sigmoid | 2.1 MB file | 1,000,000 steps in 2.3 s; state: 32 doubles; O(1) RAM |

## 10. Known Limitations (v0.3)

- Truncated BPTT (one step back through time) — no full multi-step gradients, no GRU/LSTM-style cells
- Byte-level streaming only — no text/code tokenizer (characters, subwords)
- No mini-batching, momentum, or learning-rate decay
- ReLU requires conservative learning rates on unnormalized data (see §2)
- Raw struct persistence — not portable across compilers/architectures (§8)
