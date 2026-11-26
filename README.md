# wordle-mc

High-performance Rust benchmark suite and interactive terminal UI exploring a **6-level hierarchy of Wordle-solving algorithms**—from a uniform random baseline up to Shannon entropy and 2-step game-tree lookahead—evaluated exhaustively across the full 14,855-word dictionary.

---

## Features

- **6-Level Solver Hierarchy**: Side-by-side comparison of random sampling, static & dynamic letter-frequency heuristics, worst-case minimax partitioning, 1-step expected-turn / Shannon entropy minimization, and beam-guided 2-step lookahead.
- **Fast Exhaustive & Monte Carlo Benchmarking**:
  - Precomputes the full $14{,}855 \times 14{,}855$ (`~221 MB`) base-3 feedback matrix in parallel via Rayon for $O(1)$ pattern lookups.
  - Uses lock-free level-order decision-tree traversal for deterministic solvers (`Levels 2–6`) so shared game states are solved once across all 14,855 target words.
  - Two-pass sparse bucket accumulation (`|C| < 64`) and register-only `|C| = 3` fast paths eliminate unnecessary allocations and `memset` overhead.
- **Official Hard Mode Support**: Enforces locked Green slots and cumulative Green + Yellow letter-multiplicity constraints in both benchmarks (`--hard-mode`) and the interactive TUI (`Ctrl+H`).
- **Interactive Ratatui TUI (`play` / `tui`)**: Play Wordle in the terminal alongside a live 6-level algorithm recommendation pager, `Candidate` vs. `Probe` role indicators, candidate-pool reduction history, and post-game word definitions.
- **Rich Visual & Data Exports**: Generates a standalone 5-chart interactive Plotly HTML dashboard (`report.html`), aggregate metrics (`summary.csv`, `summary.json`), and full game traces (`traces.csv`).

---

## The 6-Level Algorithm Hierarchy

| Level | CLI Slug | Strategy | Objective |
| :---: | :--- | :--- | :--- |
| **1** | `random` | **Random Baseline** | Uniformly samples from remaining consistent candidates $C$ ($P(\text{win}) = 1/\|C\|$). |
| **2** | `static-freq` | **Static Frequency** | Ranks $c \in C$ using fixed whole-dictionary unique-letter + positional frequencies. |
| **3** | `dynamic-freq` | **Dynamic Frequency** | Recomputes unique-letter + slot frequencies dynamically over the surviving pool $C$ each turn. |
| **4** | `minimax` | **Minimax (Worst-Case)** | Minimizes worst-case non-winning bucket size $\max_{p < 242} \|C_p\|$ across all allowed guesses (probe words included). |
| **5** | `entropy` | **Shannon Entropy** | Minimizes 1-step expected remaining turns $1 + \sum_{p < 242} \frac{\|C_p\|}{\|C\|} f(\|C_p\|)$ with Shannon entropy tie-breaking. |
| **6** | `lookahead` | **2-Step Lookahead** | Beam-guided ($K = 30$) 2-step search minimizing exact Turn $t$ + Turn $t+1$ expected remaining turns via contiguous bucket packing. |

### Exhaustive Benchmark Results (Normal Mode, All 14,855 Words)

Evaluated across every word in the 14,855-word dictionary as a target (including adversarial consonant traps such as `_IGHT`, `_ATCH`, and `_OUND`, with `--beam-width 30 --seed 42`):

| Lvl | Algorithm | Win Rate (≤6) | Mean Turns | Std Dev | Median | P99 | Max | Total Time | Time / Puzzle |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random Baseline | 83.12% | 5.197 | 1.574 | 5.0 | 10.0 | 16 | 45.0 ms | 3.0 µs |
| 2 | Static Frequency | 85.39% | 4.935 | 1.652 | 5.0 | 10.0 | 15 | 5.9 ms | 0.4 µs |
| 3 | Dynamic Frequency | 88.73% | 4.756 | 1.584 | 4.0 | 10.0 | 18 | 4.1 ms | 0.3 µs |
| 4 | Minimax (Worst-Case) | 99.70% | 4.278 | 0.779 | 4.0 | 6.0 | 8 | 657.6 ms | 44.3 µs |
| 5 | Shannon Entropy | 99.80% | 4.127 | 0.744 | 4.0 | 6.0 | 8 | 662.2 ms | 44.6 µs |
| 6 | 2-Step Lookahead | **99.87%** | **4.100** | **0.720** | **4.0** | **6.0** | **8** | 7.45 s | 501.8 µs |

---

## Quick Start

### Prerequisites

- [Rust](https://rustup.rs/) (1.70+ recommended; 2021 edition)

### 1. Play in the Interactive TUI

Launch the terminal game with live algorithm recommendations:

```sh
cargo run --release -- play
```

Optional flags:

```sh
cargo run --release -- play --word salet --hard-mode --beam-width 30 --seed 42
```

*(Note: `tui` and `play` are aliases. Random mystery words in the TUI are drawn from the curated 2,315-word answer list while solvers search all 14,855 valid guesses.)*

#### TUI Controls

| Key | Action |
| :--- | :--- |
| `A`–`Z` / `Backspace` | Type or edit a 5-letter guess |
| `Enter` | Submit typed guess |
| `Left` / `Right` | Cycle through solver levels (`Lvl 1` ↔ `Lvl 6`) |
| `Up` / `Down` | Select among the active solver's Top-5 recommendations |
| `Tab` / `Space` | Auto-play the highlighted recommendation |
| `Ctrl+H` | Toggle official Hard Mode on/off mid-game |
| `Ctrl+N` | Start a new random puzzle |
| `Esc` / `Ctrl+C` | Quit |

### 2. Run the Benchmark Suite

Running without a subcommand (or with `bench`) evaluates all 6 levels exhaustively across all 14,855 words and writes reports to `results/`:

```sh
cargo run --release
```

Run a sampled Monte Carlo or Hard Mode benchmark with custom options:

```sh
cargo run --release -- bench \
  --algorithms 3,4,5,6 \
  --samples 1000 \
  --seed 42 \
  --hard-mode \
  --beam-width 30 \
  --output-dir results
```

Accepted `--algorithms` values: `1`–`6`, `lvl1`–`lvl6`, `random`, `static-freq`, `dynamic-freq`, `minimax`, `entropy`, `lookahead`, or `all`.

#### Exported Benchmark Artifacts

Each `bench` run writes four files to `--output-dir` (default `results/`):

- **`report.html`**: Standalone interactive Plotly.js dashboard with 5 charts:
  1. Guess Count Distribution (`1..6, 7+`)
  2. Cumulative Win-Rate / Survival Curve (`Turns 1..12`)
  3. Candidate Pool Reduction Curve $E[\|C_t\|]$ (log scale)
  4. Speed vs. Accuracy Pareto Frontier
  5. Top-25 Hardest Target Words Heatmap (with exact guess-path tooltips)
- **`summary.csv`** & **`summary.json`**: Aggregate win rates, percentiles, turn histograms, candidate curves, and timing per algorithm.
- **`traces.csv`**: Complete per-puzzle guess sequences and remaining candidate counts (gitignored by default due to size).

---

## Project Structure

```text
wordle-mc/
├── Cargo.toml
├── data/
│   ├── words.txt           # 14,855 valid 5-letter guesses (compile-time embedded)
│   ├── answers.txt         # 2,315 curated mystery target answers
│   ├── definitions.tsv     # Concise English definitions for post-game TUI display
│   └── LICENSE-WORDNET     # Princeton WordNet 3.0 license notice for definitions.tsv
├── results/                # Sample exported dashboard and aggregate benchmark summaries
├── scripts/
│   └── verify_coverage.sh  # LLVM source-based code coverage script (macOS / Xcode)
└── src/
    ├── main.rs             # CLI entrypoint, validation, and artifact banner formatting
    ├── cli.rs              # Clap subcommands (`bench`, `tui` / `play`)
    ├── dictionary.rs       # Embedded corpus loader & static letter/slot frequency tables
    ├── engine.rs           # Base-3 feedback encoding, PatternMatrix, & Hard Mode rules
    ├── solvers.rs          # Levels 1–6 move selection & Top-K ranking implementations
    ├── sim.rs              # Parallel tree-traversal & Monte Carlo benchmark runner
    ├── report.rs           # 80-col terminal report, CSV/JSON writers, & Plotly HTML generator
    └── tui.rs              # Ratatui interactive game & live solver recommendation UI
```

---

## Testing & Coverage

Run the unit and integration test suite:

```sh
cargo test
```

On macOS with Xcode command-line tools installed, generate an LLVM line/region coverage report:

```sh
./scripts/verify_coverage.sh
```

---

## Acknowledgments & Data Attribution

Word definitions in `data/definitions.tsv` are derived from **WordNet 3.0** (Copyright 2006 by Princeton University). See [`data/LICENSE-WORDNET`](data/LICENSE-WORDNET) for full license terms.
