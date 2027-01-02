# Changelog

All notable changes to this project will be documented in this file.
The format is inspired by [Keep a Changelog](https://keepachangelog.com/); versioning follows semantic versioning.

## [Unreleased] — v0.14 (the smarter brain, part 2: causal transformer engine + Pan-African knowledge)

### Added

- **Causal transformer attention engine** — a byte-level (vocab=256) decoder-only transformer in pure standard C: token + learned positional embeddings, L pre-norm blocks (RMSNorm → causal multi-head-less self-attention with Q/K/V/W_o → residual; RMSNorm → 2-layer GELU FFN → residual), final RMSNorm and a **weight-tied LM head** (logits = h @ Eᵀ). Full **analytical cross-entropy backpropagation**. New commands: `init Transformer [vocab=256, dim=…, layers=…, ctx=…]`, `train_lm Transformer("corpus") epochs=N lr=F`, `generate Transformer("prompt") max_tokens=N [temp=F] [seed=S] -> name`, `save`/`load Transformer`, `check_causal Transformer`, `gradcheck Transformer`. Limits: dim ≤ 256, layers ≤ 4, ctx ≤ 128, ffn = 4·dim. All static arena, fixed-order loops — byte-identical reruns (no OpenMP, by design).
- **`gradcheck Transformer`** — finite-difference verification of the analytical backward pass across all 11 weight tensors (torch-style rel+abs criterion). This gate caught two real bugs during development (an in-place FFN-residual mutation that corrupted the norm input, and a stride bug in the K-gradient buffer) before they could silently degrade training.
- **v5 serialization for transformers** (`model_type = 2`): `save Transformer "file" [quant=f32|q8]` / `load Transformer "file"`, and `merge` now blends two transformer brains element-wise (dequantize → blend → save f32). This is the exact structure the open-weight converter (Qwen/SmolLM → anaf) will target next.
- **`africa/models/transformer/tiny_lm.anaf`** — the verification model: gradient check, causal-mask check (before + after training), training to CE well below the 5.545 uniform baseline, bounded deterministic generation, and an f32/q8 v5 round-trip. Runs in ~56 s on a laptop.
- **Pan-African knowledge base v3** — the Q&A brain grew from 103 words / 28 answers / 98 rows to **148 words / 52 answers / 172 rows**: regional organizations (AU, ECOWAS, EAC, SADC), major capitals (Cairo, Abuja, Nairobi, Accra, Pretoria, Kinshasa), landmarks (Victoria Falls, Lake Victoria, Madagascar), continental facts (54 countries, Nigeria most populous), and **greetings across nine African languages** (Swahili, Zulu, Hausa, Amharic, Lingala, Yoruba, Liberian Kolokwa). Held-out evaluation grew 22 → **43 phrasings, all passing**. `MAX_ANSWERS` 32 → 64, `MAX_TENSOR` 16,384 → 32,768 to fit the larger KB.
- **CI**: transformer gate (gradcheck + causal + training + CE-below-baseline + generation + v5 load + determinism diff).

### Changed

- **Website positioning** — copy and tagline move from Liberia-only framing to **"Built in Liberia for all of Africa — and low-resource hardware everywhere."** Site version banner 0.14. Chat brain retrained on the Pan-African KB ([148 → 96 → 52], 28,564 params, 33 KB q8 shard).
- QA training epochs reduced 20000 → 10000 (the larger model converges to 43/43 held-out well before the old budget; ~95 s instead of ~190 s).

### Verified

- Strict compile `-Wall -Wextra -Werror` zero warnings. Gradient check PASS on all 11 tensors. Causal mask bit-identical before and after training. CE 5.33 → 2.32 (baseline 5.545). Generation deterministic (same seed → byte-identical) and bounded by `max_tokens`. v5 f32 (135,872 B) and q8 (38,260 B) round-trip. QA held-out **43/43**. Site deterministic 15/15 files, `node --check` clean.

## [Unreleased] — v0.11 (Brain v5: quantized storage + the million-parameter ceiling)

### Added

- **Limits raised for million-parameter models** (v0.11 headline): `MAX_DIM` 64 → **512**, `MAX_TRANS` 5 → **8** (up to 7 hidden layers), `MAX_TENSOR` 4,096 → **16,384**, `MAX_CSV_COLS` 96 → 512, `MAX_GEN_CHARS` 32,768 → **262,144**. Practical ceiling: ~2.4M parameters in ~30 MB of static virtual memory (touched pages only). A [4→512→512→512→512→3] network (~1.05M parameters) trains end-to-end on Iris in **~26 seconds on a laptop**.
- **Brain v5 format** — `save`/`load` rewritten around a **portable, explicit little-endian layout** (no struct padding, no host-endian assumptions — the raw-struct caveat of v4 and older is retired): 64-byte header (magic, version, quant mode, topology), per-matrix weight blocks + f32 biases, recurrent block + state. Three storage modes: `f32`, `q8` (symmetric int8 per 32-weight group, ~3.5× smaller), `q4` (symmetric 4-bit, two weights per byte, ~6.3× smaller) — selected with `save Africa "file" [quant=f32|q8|q4]`.
- **Backward compatibility**: `load` auto-detects v5 and **legacy v4** files (raw host-endian dump, exact-size check + field validation + conversion); v3 and older are rejected with the retrain-and-resave message, as before.
- **1M-parameter bench** (`africa/models/bench/scale_1m.anaf`): trains the big net on Iris, saves f32/q8/q4, reloads each and predicts — CI gate asserts file-size ratios and prediction drift.
- **CI**: compile step now uses `-Werror`; new Brain v5 round-trip gate (size ratios + drift); corruption test retargeted into v5 weight data.

### Changed

- Quantization is a **storage format** — `load` dequantizes into the double arena, so inference, training and JS export behave identically (measured drift on the 1M bench: q8 ≤ 0.0001, q4 ≤ 0.0003 per prediction; the pasted-prompt goal of "<1.5%" is exceeded by ~50×).
- Deliberately deferred from the pasted v0.11 prompt, with rationale: **OpenMP/threads** (non-deterministic reductions conflict with the byte-identical determinism invariant) and the **double→float32 compute migration** (would shift every trained number, violating the same backward-compatibility constraint; doubles at v0.11's scale cost nothing). Both are documented for v0.12+.
- Version banner 0.11; roadmap renumbered (v0.11 = this release; GRU/embeddings → v0.12; transpiler → v0.13; self-hosting → v0.14).

### Verified

- Strict compile `-Wall -Wextra -Werror` zero warnings.
- XOR round-trip on v5 (save 212 bytes → load → predictions 0.9840/0.0176 unchanged); 1M bench deterministic across runs (4,218,956 / 1,193,996 / 667,916 bytes — **3.5× / 6.3× compression**, drift ≤ 0.0003).
- Legacy v4 path: field validation, exact-size check, corruption sweep (hand-reviewed; no v4 files ship in the repo).
- Judge: `quant=` save option added to the grammar checks; bench script judged 40/40 valid; site + QA + classic pages regenerated and verified (persona sweep clean, 13/13 files deterministic, `node --check` clean).

## [Unreleased] — v0.12 (sharded brain runtime: the site serves real brain files)

### Added

- **`export_site shard="name.w5"`** — writes the live brain next to the pages as a **v5 q8 shard** (`docs/anaf_qa.w5`, 7,200 bytes for the QA brain) and bakes the shard name into the chat data block. Bare file names only — paths and `..` are rejected (no traversal).
- **Browser sharded runtime** (`parseV5` in `site.js`): the chat fetches the shard, parses the v5 header (magic/version/quant/topology), **dequantizes q8/q4/f32 blocks in JavaScript**, validates the topology against the baked language tables, and swaps the live weights — the forward pass then runs from the fetched file. Any failure (offline, missing shard, mismatch) silently keeps the baked brain active: offline-first is preserved.
- **CI**: site gate now asserts `anaf_qa.w5` exists with the `ANAF` magic, that chat.html references the shard, and that `site.js` contains the v5 parser.

### Fixed

- **Signed-byte bug in the JS shard reader** (caught by node end-to-end verification before release): `getInt8(off) - 128` double-negated the writer's `q + 128` encoding, so every sharded weight was wrong. Corrected to `getUint8(off) - 128`; the full shard pipeline was then verified in node — capital 99%, flag 95%, boiling point honest fallback, matching the baked-brain behavior exactly.

### Changed

- Version banner 0.12.
- Deliberately deferred (rationale in roadmap): **GRU gated cells** (BPTT rewrite + determinism risk), **sandboxed draft execution** (needs interpreter re-entry design — the static `judge` remains the gate), **WebGPU** (needed at 100M scale, not at today's shard sizes; the JS dequant path is milliseconds at 1M), **open-weights converter** (requires the causal-attention operator first, v0.13+).

## [Unreleased] — v0.12.1 (the 1M-parameter brain goes live on the website)

### Added

- **Iris shard demo on the AI page** — `site.anaf` trains the 1.05M-parameter deep ReLU network (`[4→512→512→512→512→3] relu`, 100 epochs, converges to ~100% on the demo flowers in **~2 min on a laptop**), saves it as `anaf_iris.w5` (v5 q4, 668 KB), and `ai.html` gains a live numeric playground: enter four measurements, the browser fetches + dequantizes the shard and classifies the species. Verified in node through the exact site.js parser: setosa 100.0%, virginica 100.0%, and the q8/q4 round-trips are prediction-identical to f32.
- **Bench config** switched to `relu` + 100 epochs (the sigmoid deep net vanishes-gradient at this depth; ReLU converges).
- **`MAX_ANSWERS` 16 → 32** — headroom for the planned knowledge-base expansion (a QA KB v2 is queued; two background training-agent attempts failed on infrastructure errors (ECONNREFUSED), so the expansion is the next work item, not shipped here).

## [Unreleased] — v0.13 (merge command + distillation pipeline: the bridges)

### Added

- **`merge "A" + "B" -> "C" [ratio=F]`** — native model soup: loads two v5 brains of identical topology, dequantizes both (any quant mode), blends every weight/bias/recurrent value as `out = (1-r)×A + r×B` (element-wise, exact), writes v5 f32, and leaves the merged brain live for `predict`. O(1) extra RAM: B streams block-by-block through the 2 MB scratch. Topology/activation/`ce_head` mismatch or legacy v4 input fails closed.
- **`tools/distill_pipeline.py`** — knowledge distillation data generator: queries a local open model (Ollama, default `qwen2.5:3b`) to synthesize African + Coding + SME Business training pairs as JSONL with resume support. Consumer gap documented: anaf's Q&A architecture needs a fixed answer set; the JSONL→anaf-dataset converter is a roadmap item.
- **CI**: merge gate (two XOR brains with different lr → merge ratio=0.5 → loads + predicts + classifies).

### Changed

- Version banner 0.13. Roadmap renumbered: v0.13 = bridges (this release); attention/GRU → v0.14; transpiler → v0.15; self-hosting → v0.16. The open-weights converter (transformer → anaf) is deferred until the attention operator exists in the engine (v0.14) — without it, converted transformer weights cannot run.

### Verified

- Strict compile `-Wall -Wextra -Werror` zero warnings. Merge end-to-end: brain_a (1000 epochs, lr 0.05) + brain_b (10000 epochs, lr 0.5) → merged at ratio 0.5 → predictions interpolate between the parents (m1 0.83, m2 0.31). Judge accepts the merge syntax. The 1M-parameter deep ReLU iris brain (100 epochs, ~2 min) classifies all three demo species at 100%/100%/99.8%.

## [Unreleased] — v0.12.2 (the smarter brain: knowledge base v2, 22/22 held-out)

### Added

- **Knowledge base v2** — the Q&A brain grew from 62 words / 14 answers / 49 rows to **103 words / 28 answers / 98 rows**: Liberian counties (Nimba iron ore, Lofa rice, Grand Bassa/Buchanan), local languages (Kpelle, Bassa, Vai), the Nile as Africa's longest river, Lake Piso, Mount Wuteve, Providence Island (1822), rubber/cocoa exports, Algeria as Africa's largest country, plus conversational answers (welcome, how-are-you). Held-out evaluation grew 10 → **22 phrasings**.
- **Chat brain upgraded**: `[62 -> 48 -> 14]` → `[103 -> 96 -> 28]` (21,916 parameters, 3.6×) — trained in the site script, baked into chat.html and shipped as the `anaf_qa.w5` shard (25,460 bytes q8).
- New held-out coverage for every new answer, including the honest-refusal case.

### Fixed

- **Two held-out failures during iteration** (freedom→independence, montserrado): the model needed stronger training coverage for county names and a missing vocabulary word ("freedom") — fixed by adding training templates ("liberia won its freedom in 1847", "what is montserrado", per-county probes), NOT by weakening the held-out set. Hidden layer 48 → 96 for the 28-answer retrieval task.
- **Agent infrastructure note**: two background training-agent attempts for this expansion failed on connectivity errors (ECONNREFUSED); the work was completed directly. The builder's partial v2 output from the first agent attempt was found in the working tree, validated, corrected, and completed.

### Verified

- Held-out **22/22** (capital 99%, counties 100%, Nile 99%, Lake Piso 99%, boiling point honest fallback 1%); chat.html baked brain verified in node (5 questions); `anaf_qa.w5` shard re-exported (25,460 bytes q8); site deterministic 15/15; `node --check` clean.

## [Unreleased] — v0.10.2 (depth everywhere, wide AI, CI trigger truth)

### Added

- **Content depth on every page** (owner request: "so it can't just be so simple"):
  - `index.html` — "What anaf is" (the language + engine idea, the compiled-site proof) and "The road so far" (v0.1 → v0.10.2 milestone table, real history).
  - `ai.html` — "The numbers, explained" (plain-language accuracy/perplexity/cross-entropy cards), "anaf vs a cloud LLM" (honest 7-row comparison table), "What's next" (v0.11 direction framed as direction, not promises).
  - `language.html` — command families map, a full two-session walkthrough, an error gallery with fixes, and the "why so strict" philosophy section.
  - `docs.html` — brain-file v4 anatomy, the three-step site-build pipeline, a troubleshooting table, a nine-term glossary, and contributing ground rules.
  - `privacy.html` — "Verify it yourself" (three visitor-run checks: source view, network tab, offline test).
  - `terms.html` — acceptable use + no-professional-advice clause.
  - `license.html` — "Why GPLv3" + the patent-grant note + how to apply the license to derivative work.
  - `credits.html` — "Verify every number" (reproduction commands) + "Made without" (no GPU/cloud/tracking/frameworks).
  - `chat.html` — an "About this brain" details panel baked from the engine's real state (topology, params, vocab, answers, floor, final loss).
- **CI**: `on:` block broadened per owner instruction — push to `main` + `dev/**`, pull requests targeting `main`, plus `workflow_dispatch`.

### Changed

- **The AI spreads wide** (owner request): chat shell 1000px → the full 1280px wrap, chat height cap 720 → 780px, prose columns 920 → 1080px.
- Version banner 0.10.2.
- **CI stale-grep fix**: the landing-page step still asserted `"Africa AI Engine"` after the v0.10.1 rebrand renamed the title to `"anaf AI Engine"` — caught by the first dispatched run (16s failure, log-cited), fixed and re-verified. All remaining "Africa" references in CI are legitimate: language syntax (`init Africa`, `load Africa`), the engine's `[Africa]` console output grep, and step labels.
- **CI trigger investigation (evidence)**: all eight historical CI runs were `workflow_dispatch` — no push had ever created a run, while the committed workflow file demonstrably contained `push:` triggers (verified via raw.githubusercontent.com). Local git was authenticating through Git Credential Manager; `gh auth setup-git` now routes github.com git auth through the gh CLI credential (token scopes confirmed: repo + workflow). The next push is the definitive test of push-triggered CI.

### Verified

- Strict compile zero warnings; site regenerated deterministic; `node --check` clean; judge battery green; persona sweep still zero hits; all new sections render from engine state where they quote numbers.

## [Unreleased] — v0.10.1 (the website becomes anaf: docs, legal, wide layout, de-scored chat)

### Added

- **`docs.html`** — documentation hub: getting started, page guide, full command reference rendered from `COMMAND_TABLE`, the generative guide (train → score → generate → draft), the model zoo (8 models), dataset/tool license table, and an FAQ.
- **Four legal pages** — `privacy.html` (the site collects nothing; client-side inference; localStorage = theme + tour only), `terms.html` (as-is, experimental AI output, no accounts/payments), `license.html` (GPLv3 in human terms + link to the full text), `credits.html` (every dataset with source + license, built-with list). Linked from a new legal section in the nav drawer (the footer stays removed per owner decision).
- **AI page expansion** — report card table (held-out accuracy/perplexity/CE, QA 10/10, judge 14/14, determinism), "how it thinks" (alphabet / next-char CE training / seeded sampling), "what it studied" (corpus provenance), "try it yourself" (build + run commands).
- **Language page expansion** — "the name" section (anaf branding vs. the legacy `Africa` keyword, with the versioned-migration rationale), reliability (fail-fast contract), persistence (brain v4).
- **CI**: site gate now checks the five new pages, the `nav-legal` drawer, and asserts the chat has NO suggestion chips and site.js has NO confidence-bar code (regression guards for the de-scored UX).

### Changed

- **Branding**: the website, chat persona and generated copy now say **anaf** everywhere (site title/brand/hero/greeting/hints, nav CTA "Talk to anaf", export_web legacy pages included). Deliberately kept: the language keyword `Africa` in scripts, engine console `[Africa]` output, and CLI error messages (renaming those is a versioned language migration, not a copy edit — documented on the language page). Continent references ("Liberia and Africa knowledge base") unchanged.
- **Layout**: wide fluid wrap (960px → 1280px) so pages spread on wider devices like the Annita main web app; chat shell 760px → 1000px; large-screen hero/type scale; mobile upgrades: safe-area insets (notched devices), `dvh` chat height, 2-col stats / 1-col grids, scrollable table wrappers, tighter type.
- **Chat UX (owner decision)**: suggestion chips removed; confidence bars/percentages removed — answers render as clean Claude/ChatGPT-style bubbles. The model-side honesty is unchanged: the 0.30 floor and last-answer fallback still operate; the refusal simply arrives as plain text.
- Version banner 0.10.1; corpus rebuilt (site.anaf copy changes; byte-count coincidentally identical at 17,876 chars).

### Verified

- Strict compile zero warnings; corpus-refreshed gen model: **top-1 58.20%**, **perplexity 5.0** (uniform 64), CE 1.6118 — 13 points above the CI floor of 45.
- Site regeneration deterministic (11 files byte-identical across runs — re-verified post-rebrand), `node --check` clean, QA simulation on the baked brain still answers capital→monrovia, hello→greeting, unknown→honest fallback.
- Judge battery re-run: valid files 100%, syntax fixtures still caught.

## [Unreleased] — v0.10 (the judge arrives: CE head, static syntax judge, validity-gated drafting)

### Added

- **`ce` keyword on `init`** — softmax cross-entropy output head for character models. Brain format **v4** (new `ce_head` field, load-validated `∈ {0,1}`); v3 brains are rejected by the version check with a retrain-and-re-save message (the documented migration path).
- **`judge "<file>"`** — static syntax audit: parses every line as SPEC grammar (command names, argument shapes, strict numbers, quote balance) and reports per-line verdicts + valid rate. **Never executes anything.** Intentionally stricter than the engine's lenient parses: for gating drafts, "will this run?" must be answered safely. Option *semantics* stay the commands' job.
- **`draft Africa lines=N [best_of=K] ...`** — validity-gated generation: samples K candidate programs (stopping at line boundaries), judges every line, prints the best with per-line `ok`/`BAD` verdicts. Ranking makes comment spam unwinnable (candidates with code lines always outrank comment-only ones); the summary separates total valid lines from **non-comment** valid lines; candidate *k* uses `seed + k*7919` (fully deterministic); `prompt` warm-start supported.
- **`lang/tests/invalid_ce_required.anaf`** — char commands on a non-CE model fail closed with the fix in the message.
- **CI**: judge gate over every real `.anaf` script (zero invalid lines); accuracy floor 45% with perplexity + draft assertions; determinism step now covers train + generate + draft.

### Changed

- **Alphabet**: `GEN_CHARS` now includes the keyword letters `A` and `F` (generated text can spell `Africa`; drafts can be runnable, not just code-shaped) and 24 punctuation marks; other uppercase folds to lowercase; tabs/unknown chars fold to space.
- `train_chars`: softmax-CE loss (nats) + **linear lr decay to 10%**; `generate`: direct softmax log-prob sampling (the inverse-sigmoid transform is gone); `score_chars`: reports mean CE + **perplexity** (`exp(mean CE)`, uniform = 64).
- `COMMAND_TABLE` completed — `train_chars`/`generate`/`score_chars` (missed in v0.9) plus `judge`/`draft` now render on the generated language page.
- Roadmap renumbered: v0.10 = this release; GRU/embeddings/mini-batching → v0.11; transpiler → v0.12; self-hosting → v0.13.

### Verified

- Strict compile (`-Wall -Wextra`) zero warnings.
- Held-out (XOR script as unseen text, 24-file / 17,876-char corpus): **top-1 53.16%** (uniform 1.56%), **CE 1.733 nats, perplexity 5.7** (uniform 64). Identical in sandbox and repo runs.
- **Judge battery**: all 14 valid `.anaf` files at 100% (0 invalid); syntax-error fixtures still caught; semantic-failure fixtures (wrong topology, missing vocab, bad CSV *data*) correctly judged syntactically valid — the judge is syntax, not semantics.
- **Determinism**: two full train+generate+draft runs byte-identical.
- **Negative paths**: v3 brain rejected; non-CE model rejected for all four char commands; wrong topology rejected — all exit 1 with the fix in the message.
- **Site battery**: regenerated with v0.10 (banner, no footer, hamburger), 6/6 files byte-identical across runs, `node --check` clean.
- Development note (honesty per house standard): the first CE implementation carried a **sign error** (gradient ascent — loss pinned at `-log(eps)`, output collapsed to a single character). The epoch-loss printout caught it immediately; fixed to `(t − p)` descent, with a comment in `train_step` documenting why the sign matters. The judge also shipped with three bugs caught by its own battery before release (a `strchr` off-by-one that stranded callers inside quoted strings, `train`/`predict` prefix offsets landing on `(`, and a missing `)` consumption in `predict`) — all fixed and re-verified at 100%.

## [Unreleased] — v0.9 part 1 (Africa gets a pen: character-level generation)

### Added

- **`train_chars "<corpus>" epochs=N lr=F`** — character-level next-char training over a text corpus through the recurrent state (same truncated-BPTT `train_step` as stateful training). Strict option parsing (v0.7.1 standard); corpus capped at 32,768 chars (fail closed); model must be `init Africa [64 -> H -> 64]`.
- **`generate Africa length=N [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt="..."]`** — seeded autoregressive sampling: sigmoid scores → inverse-sigmoid logits → temperature → repetition penalty (default 1.5, kills "the the the" collapse) → optional top-k → softmax → xorshift32 pick. Deterministic per seed+brain; prompt warms the state.
- **`score_chars "<file>"`** — honest held-out evaluation: top-1 next-char accuracy (uniform baseline 1.56%) + mean MSE.
- **Fixed 64-character alphabet** (`GEN_CHARS`: space, newline, a–z, 0–9, 26 code punctuation marks) — identical ids on every platform and corpus, so char-trained brains need no vocab file and the v3 brain format is unchanged. Case-folded; unknown chars fold to space (documented limits).
- **`tools/build_corpus.ps1` + `africa/datasets/anaf_corpus.txt`** — Africa's homework: every `.anaf` file in the repo (23 files, ~17K chars), deterministic sorted order, LF/no-BOM, cap-enforced. SOURCES.md entry added.
- **`africa/models/gen/gen.anaf`** — trains `[64 -> 48 -> 64]` for 300 epochs on the corpus, scores held-out text, generates two sampled streams, saves the brain.
- **CI**: char-LM gate (accuracy ≥ 45% floor) + full-pipeline determinism diff (two runs byte-identical) + `invalid_train_chars.anaf` / `invalid_generate.anaf` rejection tests.

### Changed

- **Website**: hamburger navigation at every screen size (drop-panel drawer, closes on link tap); footer removed from all generated pages (owner decision).
- Version banner 0.9; roadmap renumbered — v0.9 split into part 1 (generation mechanics, shipped) and part 2 (softmax+CE head, GRU cells, embeddings, mini-batching, lr decay, validity-gated generation); transpiler → v0.10, self-hosting → v0.11.

### Verified

- Clean strict compile (`-Wall -Wextra`, zero warnings).
- Held-out top-1 next-char accuracy: **48.87–49.95%** across corpus versions (uniform baseline 1.56% — ~32×); MSE 0.76 → 0.68 over 300 epochs.
- **Determinism**: two full `gen.anaf` runs byte-identical (training + scoring + sampling + save); site regeneration 6/6 files byte-identical.
- Generated text shows real learned tokens (`africa`, `anaf`, `answe`, `->`, brackets, digits, quotes) — style, not semantics: honest limit of a 48-neuron Elman layer with MSE-on-one-hot; part 2 addresses it.
- Site battery: `node --check` clean, QA chat semantics unchanged, negative paths (no vocab, unknown option, missing folder, wrong topology) all fail closed with exit 1.

## [Unreleased] — v0.8 (the website builds itself)

### Added

- **`export_site "<dir>"`** — one command generates a complete multi-page static website into an existing folder: `index.html` (splash/loading screen + 5-slide onboarding deck remembered via `localStorage` + landing with live engine stats), `ai.html` (the AI described from the engine's real state: topology, activation, parameters, final loss, vocabulary, brain file size, "what Africa is not" honesty box), `language.html` (rendered from the engine's own command registry + the real compile-time constants — cannot drift from the code), `chat.html` (AnnitaPlug-style live chat: the trained word model baked into a data block, confidence bars, honest fallback, suggested questions), plus shared `site.css` (light/dark design system, responsive, reduced-motion) and `site.js` (theme, nav, splash, onboarding, chat runtime).
- **Command registry** (`COMMAND_TABLE` in the engine) — the language documents itself; `export_site` renders it into the language page.
- **`web/site.anaf`** — trains the QA brain and exports the full site to `docs/` (GitHub Pages).
- **Chat semantics mirror terminal `qa Africa` exactly**: 0.30 confidence floor, last-answer fallback, unknown-word hint — verified in Node against the baked weights (capital → 99% monrovia, hello → 99%, flag → 95%, boiling point → honest fallback, garbage → hint).
- **Fail-closed preconditions**: trained/loaded brain + loaded vocabulary required; vocabulary/network dimension mismatch rejected; the output folder must already exist (no mkdir, no spawning); nothing is written before the checks pass.
- **CI**: full-website export gate (page structure + `node --check docs/site.js`) and `invalid_site_export.anaf` rejection test.

### Changed

- Version banner 0.8; roadmap renumbered — website = v0.8 (shipped), generation → v0.9, transpiler → v0.10, self-hosting → v0.11 (the stale duplicate v0.6/v0.7 entries are now correctly numbered).

### Verified

- Clean compile `-Wall -Wextra` (zero warnings); site generation deterministic (two runs byte-identical across all six files); `node --check` clean; three negative paths (no vocabulary, unknown option, missing folder) fail closed with exit 1 and create no partial output.

## [Unreleased] — v0.7.1 (hardening: trust nothing that comes off disk)

### Fixed

- **Brain file integrity** — `load` now rejects files with unexpected size (trailing bytes) and sanity-checks every persisted double in the used regions (weights, biases, recurrent weights, state): non-finite (NaN/Inf) or absurd-magnitude values are refused before they can poison training. Previously a bit-flipped weight passed validation silently.
- **Strict `load_csv` column parsing** — `1junk` (any trailing garbage after the column count) is now rejected instead of silently read as `1`. The last unchecked `strtol` in the engine, closed.
- README roadmap renumbered (duplicate v0.7 entries → v0.7 + v0.8).

### Verified

- Local: NaN-flipped weight file → rejected; appended-bytes file → rejected; `1junk` → rejected; valid brain still loads.
- CI: new rejection test `invalid_csv_cols.anaf` + a corruption step that flips weight bytes (`dd`, offset 48) and appends garbage — both must be rejected.

## [Unreleased] — v0.7 (words on the web)

### Added

- **Web Q&A mode** — `export_web` auto-detects a loaded vocabulary (`load_vocab`) and exports a word-answering chat page: VOCAB + ANSWERS embedded, JS tokenizer (letters → ids → multi-hot), stateless forward pass, argmax answer with confidence, 30% floor → fallback, unknown-word hint. QA requires `layout="chat"` (enforced with a clear error).
- **`web/qa.anaf` → `docs/qa.html`** — emerald-themed Q&A page; Node-verified: capital → 99% monrovia, mountain → kilimanjaro, boiling point → honest fallback, unknown words → hint.
- **Numbers-chat letters hint** — the landing chat points to `qa.html` when a visitor types letters.
- **`js_escape()`** — answer texts pass strict JS-literal escaping (backslash, quotes, `\uXXXX` for `< > &`) plus runtime HTML escaping: no injection path from vocab files.
- **CI**: qa.html export gate (13 gates total).

### Changed

- Version banner 0.7; chat JS helpers (`escH`, `addMsg`) moved to the shared block emitted for all chat pages.

## [Unreleased] — v0.6 (words: Africa answers questions)

### Added

- **`load_vocab "<file>"`** — loads two-section word/answer tables (`[words]` + `[answers]`, contiguous ids, letters-only words, strict limits) into static engine tables.
- **`qa Africa`** — interactive word-level question answering: questions are tokenized into multi-hot bag-of-words vectors, a stateless forward pass scores every answer, the best is printed with its confidence; below a 30% confidence floor Africa prints the fallback answer (convention: last vocabulary entry) instead of guessing; zero-known-word questions get a canned hint.
- **Knowledge-base pipeline** — `tools/build_qa_dataset.ps1` compiles a curated Liberia/Africa KB (14 answers, 62 words, 49 training rows including all-zero fallback rows) into `africa/datasets/qa/africa_qa.vocab` + `africa_qa_train.csv` + held-out `africa_qa_test.txt`.
- **`africa/models/qa/qa.anaf`** — trains `[62 -> 48 -> 14]` to loss 0.000179, then enters Q&A mode.
- **`tools/test_qa.ps1`** — honest held-out evaluation: **10/10** unseen phrasings answered correctly, including the out-of-domain fallback case.
- **CI**: live QA gate asserting factual answers, the greeting, and the fallback.
- Limits: `MAX_CSV_COLS` raised 64 → 96 (wide multi-hot Q&A rows); new `MAX_ANSWERS` (16), `MAX_WORD_LEN` (24), `MAX_ANSWER_LEN` (160).

### Verified

- QA session: factual questions at 99% confidence; "boiling point of water" → honest fallback; unknown words → hint; held-out accuracy 10/10.
- Full regression suite green on the portable PRNG.

## [Unreleased] — v0.5 part 1b (web chat interface + design system + World Bank source)

### Added

- **Web chat interface** — `export_web ... layout="chat"`: bubble conversation UI where every visitor message runs a *stateful* forward pass in the browser. The recurrent weights (`w_hh`) are now exported alongside the feedforward ones, so Africa's memory genuinely carries across turns client-side (verified under Node: turn 2 differs from a stateless pass). "New session" resets memory.
- **Design system in the language** — four built-in themes (`midnight`, `daylight`, `emerald`, `sunset`; `dark`/`light` remain aliases), theme cycle toggle persisted via localStorage, `accent="#rrggbb"` custom color (strict hex validation), `layout="card|chat"`, gradient headline, soft shadows, motion, and responsive CSS down to phones.
- **World Bank data source** — `tools/fetch_data.ps1` now also fetches Liberia GDP growth + inflation (CC-BY 4.0, no key), normalizes, and documents in SOURCES.md: `liberia_indicators_norm.csv` (23 complete years) + `liberia_scaling_params.json`.

### Changed

- `docs/index.html` and `docs/iris.html` regenerated as chat pages (midnight / daylight themes).
- CI landing gate now asserts the chat UI, `forwardChat`, and the `const HH` export.

### Verified

- Chat memory under Node: turn 1 `[0,1]` → 0.9818; turn 2 `[1,1]` → 0.0192 vs stateless 0.0193 (memory changes the answer); HH 6×6 exported.
- Card layout regression intact (form, run(), theme alias dark→midnight, accent injection).
- New rejections verified: invalid theme, invalid accent, chat layout without hidden layer.
- World Bank fetch: 23 complete years (2002-2024), normalized; SOURCES.md regenerated with correct structure.

## [Unreleased] — v0.5 (part 1: conversation, web polish, first real-data pipeline)

### Added

- **`chat Africa`** — interactive stdin/stdout conversation loop: each typed line becomes a stateful forward pass; the recurrent state carries memory across turns; malformed input is reported without ending the session; ends on `quit`/`exit`/EOF.
- **export_web upgrades** — dark/light theme toggle (persisted via localStorage), `labels=` output labels, `input_labels=` input-field labels. Labels pass a strict whitelist (letters, digits, spaces, `. - ( ) / + % :`) — the only non-numeric strings that may reach generated JavaScript.
- **Iris demo page** — `web/iris.anaf` → `docs/iris.html`: light theme, species + measurement labels.
- **Dataset pipeline** — `tools/fetch_data.ps1` (zero-install PowerShell): fetches Open-Meteo archive data for Monrovia, Liberia (2024, CC-BY 4.0, no API key), drops incomplete rows, min-max normalizes to [0,1], writes raw + normalized + pairs CSVs, `scaling_params.json`, and regenerates `datasets/SOURCES.md` with URL/date/license.
- **Weather model** — `africa/models/weather/predict_temp.anaf`: next-day temperature from real Monrovia data; loss 0.0131 vs 0.0586 mean-prediction baseline (4.5× better).
- **Chat demo** — `africa/models/chat/demo.anaf` + `sine_sequence.csv`: stateful sequence learning (loss 0.0016) followed by an interactive conversation.
- **CI**: weather loss gate, piped-chat smoke test, Iris page export gate, theme-toggle assertion.

### Verified

- Chat session (piped): numeric responses, graceful recovery from malformed input, clean exit.
- Weather: 366/366 rows fetched and complete; model loss 0.0131 beats baseline 0.0586.
- Both web pages verified under Node: exact forward passes (XOR 0.98/0.02; Iris versicolor at 1.0000), labels present, toggle present.
- Full regression suite re-run: XOR, Iris, deep ReLU, 1M-step stream, landing export — all gates green on the portable PRNG.

## [Unreleased] — v0.4.1 (post-release portability fixes)

### Changed

- **Portable PRNG**: the engine now uses its own xorshift32 generator instead of libc `rand()` — weight initialization (and therefore training) is now identical on every platform. Found by CI: glibc's `rand()` stranded the deep-ReLU Iris model in a collapse basin that MinGW's `rand()` never hit.
- **Robust deep-ReLU model**: `iris_relu` resized to `[4 -> 16 -> 8 -> 3]`, lr 0.03, 10k epochs — converges to loss 0.0134 with all three test flowers at 1.0000 confidence on any platform.
- CI compile step links `-lm` (required on Linux; was missing — the first CI run caught it).
- Docs: all verified-output numbers refreshed; determinism sections rewritten (SPEC §6, ARCHITECTURE §7).

### Verified

- Full suite re-run locally on the portable PRNG: XOR (loss 0.000262), Iris sigmoid (0.0141), Iris deep ReLU (0.0134; 1.0000 × 3 flowers), stream learn (55,794 steps, EMA 0.0149 vs 0.0840 baseline), landing-page export.

## [v0.4.0] — 2026-12-30 — first public release (includes v0.1 through v0.4)

### Added

- **`load_csv` command** (`lang/src/anaf.c`): load plain numeric CSV datasets into flat-packed input/target tensors.
  - Automatic header detection, blank-line skipping, strict per-field validation
  - Column-count consistency checks, max 64 columns per row, static tensor limit enforcement
  - Errors report both the script line and the offending CSV line
- **Iris classification example** (`africa/models/iris/train.anaf`): Africa trains on the real Fisher Iris dataset (150 samples, 4 measurements, 3 one-hot-encoded species) — dominant-class confidence ≥ 0.998 on test flowers.
- **Datasets** (`africa/datasets/`): `iris.csv` (raw, with species label) and `iris_onehot.csv` (encoded targets, ready for `load_csv`).
- **CSV rejection test** (`lang/tests/invalid_csv.anaf` + `bad_data.csv`), enforced in CI.
- **CI**: Iris convergence gate added alongside the XOR gate.
- Interpreter version banner bumped to 0.2 on `dev/lang`.

### Verified

- Iris run: loss converges to 0.0148 (5000 epochs, lr 0.1); test-flower predictions `[0.9956, 0.0059, 0.0000]`, `[0.0044, 0.9999, 0.0000]`, `[0.0002, 0.0028, 0.9986]`.
- Malformed CSV rejected with script line + CSV line numbers, exit code 1.

### Added (v0.3)

- **Multi-hidden-layer networks** — `init Africa [4 -> 8 -> 4 -> 3]` (up to 4 hidden layers, 64 neurons per layer).
- **Selectable activations** — `sigmoid` (default), `relu`, `tanh` for hidden layers; output layer always sigmoid.
- **Recurrent (Elman) state** — `stateful` train/predict options, `reset Africa` command, truncated BPTT through time for recurrent gradients.
- **`stream Africa "<file>" [steps=N] [lr=F] [learn]`** — disk streaming through the fixed-size state in O(1) RAM; default cap 1,000,000 steps; `learn` mode trains next-step prediction.
- **`speak <var> max=N`** — language-level output budget.
- **Versioned brain files** — magic header `ANAF` + format version 3; old v0.1/v0.2 brains rejected with an explicit migration message.
- **Models** — `africa/models/iris_relu` (deep ReLU Iris) and `africa/models/context/stream_demo` (1M-step streaming).
- **Tests & CI** — `invalid_activation.anaf` rejection test; `speak max=1` in the stress test; CI gates for the deep ReLU model and the streaming loss (must beat the 0.0840 uniform-byte baseline).
- **Docs** — SPEC and ARCHITECTURE rewritten for v0.3 (multi-layer math, BPTT, honest streaming section).

### Changed (v0.3)

- Weight initialization: fan-in-scaled (Xavier/He) with zero biases (was: uniform ±1). `MAX_TENSOR` raised to 4096; new limits `MAX_DIM` 64, `MAX_TRANS` 5.
- Brain file format is versioned — **v0.1/v0.2 brains are incompatible** (retrain and re-save).

### Verified (v0.3)

- Deep ReLU Iris `[4 -> 8 -> 4 -> 3]` (lr 0.05): loss 0.0177; all three test flowers at 1.0000 confidence.
- XOR and sigmoid-Iris models re-verified on the rewritten engine: loss 0.000251 and 0.0139; all CI grep patterns still match.
- Streaming learn on `lang/src/anaf.c`: 39,860 steps, EMA loss 0.0151 vs 0.0840 uniform-byte baseline.
- Streaming 1,000,000 steps from a 2.1 MB file: 2.3 s, state fixed at 32 doubles (O(1) RAM confirmed).
- Dying-ReLU documented: lr 0.2 collapses the deep relu net on unnormalized Iris (loss frozen at 0.3276); lr 0.05 converges.

### Added (v0.4)

- **`export_web` command** — bakes Africa's trained weights into a single self-contained HTML page with a live in-browser playground (generated JavaScript forward pass; no server, no dependencies). All script-supplied strings are HTML-escaped; only numbers reach the generated JavaScript.
- **Landing page** — `web/landing.anaf` trains Africa on XOR and exports `docs/index.html` (4.6 KB). Verified with Node: the embedded JS reproduces the XOR truth table (0.0103 / 0.9844 / 0.9816 / 0.0235).
- **Comment rule fix** — `//` inside double-quoted strings is now a literal, so URLs (`https://...`) survive inside quoted option values.
- **Tests & CI** — `invalid_export.anaf` rejection test; landing-page export gate.

### Changed (v0.4)

- Interpreter version banner 0.4; `export_web` options are strict (unknown options/values rejected with line numbers).

## [v0.1.0] — 2026-12-29

### Added

- **annita_africa language v0.1** (`lang/`): single-file C interpreter (`lang/src/anaf.c`), zero dependencies, static arena memory with strict bounds checking.
  - Commands: `init`, `data`, `let`, `train`, `predict`, `speak`, `save`, `load`
  - Formal language specification (`lang/docs/SPEC.md`)
  - Safety tests: multi-row tensor stress test and malformed-script rejection tests (`lang/tests/`)
- **Africa neural engine v0.1** (`africa/`): two-layer MLP (sigmoid) with real backpropagation, deterministic weight seeding, and binary brain persistence.
  - XOR training pipeline and cross-process persistence verification (`africa/models/xor/`)
  - Architecture & mathematics documentation (`africa/docs/ARCHITECTURE.md`)
- **CI**: GitHub Actions workflow that compiles with `-Wall -Wextra`, gates on XOR convergence and brain persistence, and verifies that malformed scripts are rejected safely.
- Governance: `README.md`, `CONTRIBUTING.md`, `LICENSE` (GPLv3), `.gitignore`.

### Verified

- Africa learns XOR from random weights: loss 0.25 → 0.000188 in 10,000 epochs (lr 0.5); final predictions 0.01 / 0.98 / 0.99 / 0.01.
- Trained brain (~12 KB) reloads and answers correctly in a fresh process.
- Interpreter compiles clean with `-Wall -Wextra` (zero warnings).
