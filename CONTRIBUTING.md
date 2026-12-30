# Contributing to annita-africa

Thanks for helping build a free, independent, offline-first AI stack. This project follows the spirit of Linux: small, transparent, and improved in the open.

## Ground Rules (non-negotiable)

These invariants keep annita_africa tiny, fast, and secure. Pull requests that break them will not be merged:

1. **Standard C only.** No external libraries, no compiler-specific extensions. The engine must build with plain `cc` / `gcc` / `clang` / `tcc`.
2. **No dynamic allocation.** The engine uses a static arena exclusively — no `malloc` / `free` at runtime.
3. **Bounds-check every input.** Every tensor write, name copy, and network index must be validated against the `MAX_*` constants in `lang/src/anaf.c`. Errors print `[anaf Error][Line N]` and exit with code 1.
4. **Respect folder boundaries.** Language/runtime changes go in `lang/`; models, datasets, and neural experiments go in `africa/`.
5. **Keep CI green.** Every push must pass: strict compile, XOR convergence gate, brain-persistence check, and malformed-script rejection tests.
6. **Keep generated output escaped.** Anything `export_web` writes from script strings must be HTML-escaped; only numbers may enter generated JavaScript.

## Getting Started

```bash
# Build (from the repository root)
# Windows (MinGW):
gcc lang\src\anaf.c -O2 -Wall -Wextra -o anaf.exe
# Linux / macOS:
cc lang/src/anaf.c -O2 -Wall -Wextra -lm -o anaf

# Verify everything works
./anaf africa/models/xor/train.anaf     # Africa must learn XOR (p0/p3 ~ 0.0, p1/p2 ~ 1.0)
./anaf africa/models/xor/verify.anaf    # saved brain must load and answer correctly
./anaf lang/tests/bounds_check.anaf     # multi-row tensor stress test
```

Run scripts from the repository root — brain files are written to the current working directory.

## Branch Model

| Branch        | Purpose                                        |
| :------------ | :--------------------------------------------- |
| `main`        | stable, CI-verified releases only              |
| `dev/lang`    | language & runtime development (`lang/`)       |
| `dev/africa`  | models & neural architecture development       |

Create feature branches from the relevant dev branch and open pull requests against `main`.

## Testing Requirements

- **New language features:** add a runnable example (under `africa/models/` or `lang/tests/`) and document the syntax in `lang/docs/SPEC.md`.
- **Engine/math changes:** XOR must still converge. If learned values shift, update the grep patterns in `.github/workflows/ci.yml` and explain why in your PR.
- **New error paths:** add a rejection test (a script that *must* fail) when you introduce a new class of malformed input.

## Good First Issues

- Leaky ReLU (with alpha) and per-layer activation choice
- Full backpropagation-through-time and GRU-style cells (deeper temporal modeling)
- Mini-batch training and learning-rate decay
- A text/code tokenizer so `stream` learns characters instead of raw bytes
- More `fetch_data.ps1` sources (World Bank indicators, more Open-Meteo cities)
- More examples: AND / OR / NOR gates, number-sequence prediction

## License

By contributing, you agree that your contributions will be licensed under the **GNU General Public License v3.0**, the license of this project (see `LICENSE`).
