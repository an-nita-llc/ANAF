# Africa Neural Engine — Architecture

**Version:** 0.1 · **Runs on:** the `lang/` runtime, invoked from `.anaf` scripts · **Companion doc:** `lang/docs/SPEC.md`

## 1. Topology

Africa v0.1 is a fully-connected two-layer multilayer perceptron (MLP):

```text
inputs (in)  --W_ih-->  hidden (hid)  --W_ho-->  outputs (out)
              + b_h       sigmoid            + b_o    sigmoid
```

| Parameter | Shape              | Max size            |
| :-------- | :----------------- | :------------------ |
| `W_ih`    | `[MAX_IN][MAX_HID]`| 32×32 = 1024 doubles |
| `b_h`     | `[MAX_HID]`        | 32 doubles           |
| `W_ho`    | `[MAX_HID][MAX_OUT]`| 32×16 = 512 doubles |
| `b_o`     | `[MAX_OUT]`        | 16 doubles           |

Maximum brain size: 1584 doubles + 4 ints ≈ **12.7 KB**, statically allocated inside the `AfricaBrain` struct. The XOR model (2→4→1) uses 29 weights + 5 biases = 27 parameters.

## 2. Forward Pass

For an input vector `x`:

- `h = σ(W_ihᵀx + b_h)` — hidden activations
- `y = σ(W_hoᵀh + b_o)` — output predictions

where `σ(z) = 1 / (1 + e^-z)` is numerically clamped: `σ(z) = 0` for `z < -45` and `σ(z) = 1` for `z > 45` (beyond ±45, sigmoid is already 0/1 to double precision; the clamp prevents `exp` overflow).

Outputs live in `(0, 1)` and are interpreted as confidence scores.

## 3. Loss Function

Mean squared error per sample:

```text
L(x, t) = Σ_k (t_k - y_k)^2
```

The epoch loss printed by the interpreter is the mean of `L` over all samples in the dataset.

## 4. Backpropagation

Using `σ'(z) = σ(z) · (1 - σ(z))`:

1. **Output deltas:** `δ_o = (t - y) ⊙ σ'(y)`
2. **Hidden deltas:** `δ_h = (W_ho · δ_o) ⊙ σ'(h)`
3. **Weight updates** (learning rate `η` = `lr`):
   - `W_ho += η · δ_o hᵀ` and `b_o += η · δ_o`
   - `W_ih += η · δ_h xᵀ` and `b_h += η · δ_h`

All deltas and activations are computed from the *current* forward pass before any weights are touched in that step. (The implementation updates `W_ho`/`b_o` first, then `W_ih`/`b_h` — safe because `δ_h` was already computed from the pre-update `W_ho`.)

## 5. Training Schedule

Online (batch-size-1) gradient descent: for each epoch, every sample triggers one full forward + backward + update cycle. No mini-batching, no momentum, and no learning-rate decay in v0.1.

**XOR reference run** (2→4→1, 4 samples, lr = 0.5):

| Epoch  | Loss     |
| :----- | :------- |
| 1,000  | 0.007077 |
| 5,000  | 0.000457 |
| 10,000 | 0.000188 |

Final predictions: `0.0127, 0.9841, 0.9892, 0.0148` for inputs `(0,0), (0,1), (1,0), (1,1)`. Wall time: well under one second on a modern CPU.

**Iris reference run** (4→8→3, 150 samples loaded from CSV via `load_csv`, lr = 0.1, 5000 epochs): final mean loss 0.0148; dominant-class confidence ≥ 0.998 on the three test flowers. Online SGD on 150 samples produces visible mid-training loss oscillation — expected behavior at this learning rate, settling as the loss floor is approached.

## 6. Determinism

`init` calls `srand(42)` before seeding weights, so the same script produces identical weights, losses, and predictions on the same platform (cross-platform identity holds only where `rand()` implementations match). This determinism is what makes the CI verification gate possible.

## 7. Persistence Format (`save` / `load`)

The brain is serialized as a raw `fwrite` of the `AfricaBrain` struct (~12.7 KB):

```text
[initialized:int][in:int][hid:int][out:int][W_ih...][b_h...][W_ho...][b_o...]
```

- `load` validates every field against the static limits before replacing the live brain; truncated, corrupted, or out-of-range files are rejected with an error.
- **Portability caveat:** a raw struct dump only round-trips on the same compiler, architecture, and endianness. A portable, versioned format (magic header + explicit float layout) is planned for v0.2/v0.3.

## 8. Known Limitations (v0.1)

- Sigmoid activation only (no ReLU / tanh) — planned v0.2/v0.3
- Single hidden layer only — planned v0.3
- No learning-rate decay, momentum, or mini-batching
- Raw struct persistence (see §7)
