use crate::dictionary::{Dictionary, WordId};
use crate::engine::{HardModeConstraints, PatternMatrix, NUM_PATTERNS, WIN_PATTERN};
use crate::solvers::{select_move, AlgorithmId, SolverConfig, SolverTables};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Maximum number of turns simulated per puzzle before recording it as unsolved (`20+`).
pub const MAX_TURNS: usize = 20;

/// Configuration for running an exhaustive or sampled Monte Carlo benchmark across algorithms.
#[derive(Clone, Debug)]
pub struct BenchmarkConfig {
    /// Ordered list of algorithms to evaluate.
    pub algorithms: Vec<AlgorithmId>,
    /// Optional number of randomly sampled target puzzles (`None` = exhaustive `14,855`).
    pub samples: Option<usize>,
    /// RNG seed used both for target word sampling and for `Level1Random`.
    pub seed: u64,
    /// Whether official Wordle Hard Mode constraints are enforced on guesses.
    pub hard_mode: bool,
    /// Beam width `K` for `Level6Lookahead`.
    pub beam_width: usize,
    /// Whether to print per-algorithm progress lines to stderr/stdout during execution.
    pub show_progress: bool,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            algorithms: AlgorithmId::ALL.to_vec(),
            samples: None,
            seed: 42,
            hard_mode: false,
            beam_width: 30,
            show_progress: false,
        }
    }
}

/// Complete step-by-step trace of a single simulated Wordle puzzle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PuzzleTrace {
    /// Target word identifier (`0..dict.len()`).
    pub target_id: WordId,
    /// Lowercase 5-letter target word string.
    pub target_word: String,
    /// Algorithm that played this puzzle.
    pub algorithm: AlgorithmId,
    /// Total number of turns taken (`1..=20`). Capped at `20` if unsolved after `MAX_TURNS`.
    pub turns: u8,
    /// `true` if the puzzle was solved in `<= 6` guesses.
    pub won_in_6: bool,
    /// `true` if the puzzle achieved `WIN_PATTERN` (`242`) within `1..=MAX_TURNS`.
    pub solved: bool,
    /// Sequence of guess `WordId`s played on each turn (`len == turns`).
    pub guesses: Vec<WordId>,
    /// Sequence of lowercase 5-letter guess words played on each turn (`len == turns`).
    pub guess_words: Vec<String>,
    /// Sequence of base-3 feedback pattern bytes (`0..=242`) received on each turn.
    pub patterns: Vec<u8>,
    /// Number of remaining candidate words in `C` immediately before each turn (`len == turns`).
    pub candidates_before_turn: Vec<u32>,
}

/// Aggregate statistical and timing metrics for a single algorithm across `num_puzzles`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlgorithmMetrics {
    /// Algorithm identifier.
    pub algorithm: AlgorithmId,
    /// Human-readable algorithm display name.
    pub algorithm_name: String,
    /// Complexity hierarchy level (`1..=6`).
    pub level: u8,
    /// Total number of target puzzles evaluated (`N`).
    pub num_puzzles: usize,
    /// Number of puzzles solved in `<= 6` turns.
    pub wins_in_6: usize,
    /// Percentage (`0.0..=100.0`) of puzzles solved in `<= 6` turns.
    pub win_rate_6: f64,
    /// Number of puzzles still unsolved after `MAX_TURNS = 20`.
    pub unsolved_at_20: usize,
    /// Sample mean of turn counts across all `num_puzzles` (unsolved capped at `20`).
    pub mean_guesses: f64,
    /// Sample standard deviation (`N - 1` denominator for `N > 1`, `0.0` for `N <= 1`).
    pub std_dev_guesses: f64,
    /// Exact 50th percentile (median) of turn counts.
    pub median_guesses: f64,
    /// Exact 90th percentile of turn counts (linear interpolation).
    pub p90_guesses: f64,
    /// Exact 99th percentile of turn counts (linear interpolation).
    pub p99_guesses: f64,
    /// Worst-case (maximum) turns taken across all evaluated puzzles.
    pub max_guesses: u8,
    /// Histogram of solve turns: indices `1..=20` hold counts solved at turn `t`,
    /// and index `0` holds the count of puzzles unsolved after turn 20.
    pub guess_histogram: [u32; 21],
    /// Population-mean remaining candidate pool size `E[|C_t|]` before turn `t in 1..=20`,
    /// where puzzles already solved prior to turn `t` contribute `0`.
    pub mean_candidates_by_turn: [f64; MAX_TURNS],
    /// Total wall-clock execution time for this algorithm in milliseconds.
    pub total_time_ms: f64,
    /// Amortized wall-clock execution time per puzzle in microseconds.
    pub amortized_us_per_puzzle: f64,
}

/// Complete benchmark output containing configuration metadata, per-algorithm summary metrics,
/// and per-puzzle traces aligned with `target_ids`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkResults {
    /// Whether official Wordle Hard Mode was enabled.
    pub hard_mode: bool,
    /// Beam width `K` used for Level 6 Lookahead.
    pub beam_width: usize,
    /// RNG seed used for target sampling and Level 1 Random.
    pub seed: u64,
    /// Number of target puzzles evaluated per algorithm (`target_ids.len()`).
    pub num_targets: usize,
    /// Sorted list of target `WordId`s evaluated by every algorithm.
    pub target_ids: Vec<WordId>,
    /// Aggregate summary metrics for each evaluated algorithm.
    pub metrics: Vec<AlgorithmMetrics>,
    /// Per-puzzle traces for each evaluated algorithm (`traces_by_algorithm[alg_idx][target_idx]`).
    pub traces_by_algorithm: Vec<Vec<PuzzleTrace>>,
}

/// Deterministically samples target `WordId`s from `0..n_dict` using `ChaCha8Rng::seed_from_u64(seed)`.
///
/// - If `samples` is `None` or `>= n_dict`, returns all `(0..n_dict as WordId).collect()`.
/// - Otherwise, performs a partial Fisher-Yates shuffle to pick `samples` distinct `WordId`s
///   and sorts them in ascending order so all algorithms evaluate the exact same sorted target list.
pub fn sample_targets(n_dict: usize, samples: Option<usize>, seed: u64) -> Vec<WordId> {
    assert!(
        n_dict <= (u16::MAX as usize),
        "n_dict ({}) exceeds WordId capacity",
        n_dict
    );
    let mut pool: Vec<WordId> = (0..n_dict as WordId).collect();
    let Some(k) = samples else {
        return pool;
    };
    if k >= n_dict {
        return pool;
    }
    if k == 0 {
        return Vec::new();
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in 0..k {
        let pick_offset = rng.gen_range(0..(n_dict - i));
        pool.swap(i, i + pick_offset);
    }
    pool.truncate(k);
    pool.sort_unstable();
    pool
}

/// Simulates a single Wordle puzzle from Turn 1 up to [`MAX_TURNS`] against `target_id`.
pub fn simulate_single_puzzle(
    algo: AlgorithmId,
    target_id: WordId,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    config: &SolverConfig,
    parallel: bool,
) -> PuzzleTrace {
    let n = dict.len();
    assert!(
        (target_id as usize) < n,
        "target_id {} out of range 0..{}",
        target_id,
        n
    );

    let mut candidates: Vec<WordId> = (0..n as WordId).collect();
    let all_words: Vec<WordId> = (0..n as WordId).collect();
    let mut hard_allowed: Vec<WordId> = if config.hard_mode && algo.level() >= 4 {
        all_words.clone()
    } else {
        Vec::new()
    };
    let mut constraints = HardModeConstraints::new();

    let mut guesses = Vec::with_capacity(6);
    let mut guess_words = Vec::with_capacity(6);
    let mut patterns = Vec::with_capacity(6);
    let mut candidates_before_turn = Vec::with_capacity(6);
    let mut solved = false;

    for turn in 1..=MAX_TURNS {
        candidates_before_turn.push(candidates.len() as u32);

        let allowed_slice: &[WordId] = if config.hard_mode && algo.level() >= 4 {
            &hard_allowed
        } else {
            &all_words
        };

        let guess_id = select_move(
            algo,
            dict,
            matrix,
            tables,
            &candidates,
            allowed_slice,
            &constraints,
            config,
            turn,
            target_id as u64,
            parallel,
        );

        let pat = matrix.get(guess_id, target_id);
        guesses.push(guess_id);
        guess_words.push(dict.get_str(guess_id).to_string());
        patterns.push(pat);

        if pat == WIN_PATTERN {
            solved = true;
            break;
        }

        if turn < MAX_TURNS {
            let row = matrix.row(guess_id);
            candidates.retain(|&c| row[c as usize] == pat);

            if config.hard_mode {
                constraints.update(&dict.words[guess_id as usize].bytes, pat);
                if algo.level() >= 4 {
                    hard_allowed.retain(|&w| constraints.is_satisfied_by(&dict.words[w as usize]));
                }
            }
        }
    }

    let turns = guesses.len() as u8;
    let won_in_6 = solved && turns <= 6;

    PuzzleTrace {
        target_id,
        target_word: dict.get_str(target_id).to_string(),
        algorithm: algo,
        turns,
        won_in_6,
        solved,
        guesses,
        guess_words,
        patterns,
        candidates_before_turn,
    }
}

/// Active decision-tree node during lock-free level-order benchmark evaluation of a
/// deterministic solver (`Levels 2..=6`).
struct StateNode {
    /// Remaining candidate pool `C` (filtered from the full dictionary `0..dict.len()`).
    candidates: Vec<WordId>,
    /// Allowed guess pool `V_allowed` in Hard Mode for Levels 4..=6 (empty when unused).
    allowed_guesses: Vec<WordId>,
    /// Cumulative Hard Mode constraints along this pattern branch.
    constraints: HardModeConstraints,
    /// Indices (`0..target_ids.len()`) of benchmarked target words following this branch.
    active_targets: Vec<usize>,
    /// Sequence of guess `WordId`s played on prior turns along this branch.
    guess_history: Vec<WordId>,
    /// Sequence of feedback patterns observed on prior turns along this branch.
    pattern_history: Vec<u8>,
    /// Remaining candidate counts `|C_t|` recorded before each prior turn along this branch.
    candidate_history: Vec<u32>,
}

/// Constructs a completed [`PuzzleTrace`] for `target_id` at the current turn.
#[inline]
#[allow(clippy::too_many_arguments)]
fn build_completed_trace(
    dict: &Dictionary,
    algo: AlgorithmId,
    target_id: WordId,
    guess_history: &[WordId],
    pattern_history: &[u8],
    candidate_history: &[u32],
    guess_id: WordId,
    pat: u8,
    c_before: u32,
) -> PuzzleTrace {
    let turns_usize = guess_history.len() + 1;
    let mut guesses = Vec::with_capacity(turns_usize);
    guesses.extend_from_slice(guess_history);
    guesses.push(guess_id);

    let guess_words: Vec<String> = guesses
        .iter()
        .map(|&gid| dict.get_str(gid).to_string())
        .collect();

    let mut patterns = Vec::with_capacity(turns_usize);
    patterns.extend_from_slice(pattern_history);
    patterns.push(pat);

    let mut candidates_before_turn = Vec::with_capacity(turns_usize);
    candidates_before_turn.extend_from_slice(candidate_history);
    candidates_before_turn.push(c_before);

    let turns = turns_usize as u8;
    let solved = pat == WIN_PATTERN;
    let won_in_6 = solved && turns <= 6;

    PuzzleTrace {
        target_id,
        target_word: dict.get_str(target_id).to_string(),
        algorithm: algo,
        turns,
        won_in_6,
        solved,
        guesses,
        guess_words,
        patterns,
        candidates_before_turn,
    }
}

/// Expands a single [`StateNode`] at `turn`, returning completed `(target_idx, PuzzleTrace)` pairs
/// and child [`StateNode`]s for `turn + 1`.
#[allow(clippy::too_many_arguments)]
fn expand_state_node(
    mut node: StateNode,
    turn: usize,
    algo: AlgorithmId,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    solver_config: &SolverConfig,
    all_words: &[WordId],
    target_ids: &[WordId],
    parallel_move: bool,
) -> (Vec<(usize, PuzzleTrace)>, Vec<StateNode>) {
    let c_before = node.candidates.len() as u32;
    let track_allowed = solver_config.hard_mode && algo.level() >= 4;
    let allowed_slice: &[WordId] = if track_allowed {
        &node.allowed_guesses
    } else {
        all_words
    };

    let guess_id = select_move(
        algo,
        dict,
        matrix,
        tables,
        &node.candidates,
        allowed_slice,
        &node.constraints,
        solver_config,
        turn,
        0,
        parallel_move,
    );

    let row_g = matrix.row(guess_id);
    let mut completed = Vec::new();

    // Map each active non-winning pattern `p` hit by `node.active_targets` to a compact child index.
    let mut pat_to_child = [u16::MAX; NUM_PATTERNS];
    let mut child_patterns: Vec<u8> = Vec::new();
    let mut child_targets: Vec<Vec<usize>> = Vec::new();

    for &t_idx in &node.active_targets {
        let target_id = target_ids[t_idx];
        let pat = row_g[target_id as usize];

        if pat == WIN_PATTERN || turn == MAX_TURNS {
            let trace = build_completed_trace(
                dict,
                algo,
                target_id,
                &node.guess_history,
                &node.pattern_history,
                &node.candidate_history,
                guess_id,
                pat,
                c_before,
            );
            completed.push((t_idx, trace));
        } else {
            let p_usize = pat as usize;
            let c_idx = pat_to_child[p_usize];
            if c_idx == u16::MAX {
                let new_idx = child_patterns.len();
                pat_to_child[p_usize] = new_idx as u16;
                child_patterns.push(pat);
                child_targets.push(vec![t_idx]);
            } else {
                child_targets[c_idx as usize].push(t_idx);
            }
        }
    }

    let num_children = child_patterns.len();
    if num_children == 0 {
        return (completed, Vec::new());
    }

    // Fast path when all surviving targets in this node follow a single feedback pattern `p0`:
    // mutate `node`'s vectors in-place without allocating new vectors!
    if num_children == 1 {
        let p0 = child_patterns[0];
        node.candidates.retain(|&c| row_g[c as usize] == p0);
        if solver_config.hard_mode {
            node.constraints
                .update(&dict.words[guess_id as usize].bytes, p0);
            if track_allowed {
                let updated_constraints = node.constraints;
                node.allowed_guesses
                    .retain(|&w| updated_constraints.is_satisfied_by(&dict.words[w as usize]));
            }
        }
        node.active_targets = child_targets.pop().unwrap();
        node.guess_history.push(guess_id);
        node.pattern_history.push(p0);
        node.candidate_history.push(c_before);
        return (completed, vec![node]);
    }

    // Multiple surviving branches: partition `node.candidates` in a single pass across active children.
    let mut child_candidates: Vec<Vec<WordId>> = vec![Vec::new(); num_children];
    for &c in &node.candidates {
        let p = row_g[c as usize] as usize;
        let c_idx = pat_to_child[p];
        if c_idx != u16::MAX {
            child_candidates[c_idx as usize].push(c);
        }
    }

    let guess_bytes = &dict.words[guess_id as usize].bytes;
    let mut children = Vec::with_capacity(num_children);

    for ((pat, targets), cands) in child_patterns
        .into_iter()
        .zip(child_targets)
        .zip(child_candidates)
    {
        let next_constraints = if solver_config.hard_mode {
            node.constraints.updated(guess_bytes, pat)
        } else {
            node.constraints
        };

        let next_allowed = if track_allowed {
            node.allowed_guesses
                .iter()
                .copied()
                .filter(|&w| next_constraints.is_satisfied_by(&dict.words[w as usize]))
                .collect()
        } else {
            Vec::new()
        };

        let mut next_guesses = Vec::with_capacity(node.guess_history.len() + 1);
        next_guesses.extend_from_slice(&node.guess_history);
        next_guesses.push(guess_id);

        let mut next_patterns = Vec::with_capacity(node.pattern_history.len() + 1);
        next_patterns.extend_from_slice(&node.pattern_history);
        next_patterns.push(pat);

        let mut next_cand_hist = Vec::with_capacity(node.candidate_history.len() + 1);
        next_cand_hist.extend_from_slice(&node.candidate_history);
        next_cand_hist.push(c_before);

        children.push(StateNode {
            candidates: cands,
            allowed_guesses: next_allowed,
            constraints: next_constraints,
            active_targets: targets,
            guess_history: next_guesses,
            pattern_history: next_patterns,
            candidate_history: next_cand_hist,
        });
    }

    (completed, children)
}

/// Runs the lock-free level-order decision-tree traversal for a deterministic algorithm (`Levels 2..=6`).
fn run_deterministic_tree(
    algo: AlgorithmId,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    solver_config: &SolverConfig,
    target_ids: &[WordId],
) -> Vec<PuzzleTrace> {
    let num_targets = target_ids.len();
    if num_targets == 0 {
        return Vec::new();
    }

    let n = dict.len();
    let all_words: Vec<WordId> = (0..n as WordId).collect();
    let root_allowed = if solver_config.hard_mode && algo.level() >= 4 {
        all_words.clone()
    } else {
        Vec::new()
    };

    let root = StateNode {
        candidates: all_words.clone(),
        allowed_guesses: root_allowed,
        constraints: HardModeConstraints::new(),
        active_targets: (0..num_targets).collect(),
        guess_history: Vec::with_capacity(6),
        pattern_history: Vec::with_capacity(6),
        candidate_history: Vec::with_capacity(6),
    };

    let mut traces_opt: Vec<Option<PuzzleTrace>> = vec![None; num_targets];
    let mut states = vec![root];

    for turn in 1..=MAX_TURNS {
        if states.is_empty() {
            break;
        }

        if states.len() == 1 {
            // Single state (e.g., Turn 1 root): parallelize inside `select_move` across all 8 cores.
            let single_node = states.pop().unwrap();
            let (completed, next_states) = expand_state_node(
                single_node,
                turn,
                algo,
                dict,
                matrix,
                tables,
                solver_config,
                &all_words,
                target_ids,
                true,
            );
            for (t_idx, trace) in completed {
                traces_opt[t_idx] = Some(trace);
            }
            states = next_states;
        } else {
            // Multiple active states (Turn >= 2): evaluate states in parallel via Rayon while
            // keeping each state's internal `select_move` sequential (`parallel_move = false`).
            let batch_results: Vec<(Vec<(usize, PuzzleTrace)>, Vec<StateNode>)> = states
                .into_par_iter()
                .map(|node| {
                    expand_state_node(
                        node,
                        turn,
                        algo,
                        dict,
                        matrix,
                        tables,
                        solver_config,
                        &all_words,
                        target_ids,
                        false,
                    )
                })
                .collect();

            let total_next: usize = batch_results.iter().map(|(_, ch)| ch.len()).sum();
            let mut next_states = Vec::with_capacity(total_next);
            for (completed, mut children) in batch_results {
                for (t_idx, trace) in completed {
                    traces_opt[t_idx] = Some(trace);
                }
                next_states.append(&mut children);
            }
            states = next_states;
        }
    }

    traces_opt
        .into_iter()
        .map(|opt| opt.expect("every target puzzle must complete within 1..=MAX_TURNS"))
        .collect()
}

/// Computes exact linear-interpolated percentile (`p in 0.0..=1.0`) from a non-empty sorted slice.
#[inline]
fn percentile_sorted(sorted: &[u8], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0] as f64;
    }
    let idx = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    (sorted[lo] as f64) * (1.0 - frac) + (sorted[hi] as f64) * frac
}

/// Aggregates [`AlgorithmMetrics`] from a slice of completed [`PuzzleTrace`]s and wall-clock duration.
pub fn compute_algorithm_metrics(
    algo: AlgorithmId,
    traces: &[PuzzleTrace],
    total_time_ms: f64,
) -> AlgorithmMetrics {
    let num_puzzles = traces.len();
    if num_puzzles == 0 {
        return AlgorithmMetrics {
            algorithm: algo,
            algorithm_name: algo.display_name().to_string(),
            level: algo.level(),
            num_puzzles: 0,
            wins_in_6: 0,
            win_rate_6: 0.0,
            unsolved_at_20: 0,
            mean_guesses: 0.0,
            std_dev_guesses: 0.0,
            median_guesses: 0.0,
            p90_guesses: 0.0,
            p99_guesses: 0.0,
            max_guesses: 0,
            guess_histogram: [0u32; 21],
            mean_candidates_by_turn: [0.0f64; MAX_TURNS],
            total_time_ms,
            amortized_us_per_puzzle: 0.0,
        };
    }

    let mut wins_in_6 = 0usize;
    let mut unsolved_at_20 = 0usize;
    let mut guess_histogram = [0u32; 21];
    let mut sum_candidates = [0u64; MAX_TURNS];
    let mut sorted_turns = Vec::with_capacity(num_puzzles);
    let mut sum_turns = 0u64;

    for trace in traces {
        let t = trace.turns.clamp(1, MAX_TURNS as u8);
        sorted_turns.push(t);
        sum_turns += t as u64;

        if trace.won_in_6 {
            wins_in_6 += 1;
        }
        if trace.solved {
            guess_histogram[t as usize] += 1;
        } else {
            unsolved_at_20 += 1;
            guess_histogram[0] += 1;
        }

        for (turn_idx, &c_count) in trace
            .candidates_before_turn
            .iter()
            .take(MAX_TURNS)
            .enumerate()
        {
            sum_candidates[turn_idx] += c_count as u64;
        }
    }

    sorted_turns.sort_unstable();
    let n_f64 = num_puzzles as f64;
    let win_rate_6 = (wins_in_6 as f64) * 100.0 / n_f64;
    let mean_guesses = (sum_turns as f64) / n_f64;

    let std_dev_guesses = if num_puzzles > 1 {
        let var_sum: f64 = sorted_turns
            .iter()
            .map(|&t| {
                let diff = (t as f64) - mean_guesses;
                diff * diff
            })
            .sum();
        (var_sum / ((num_puzzles - 1) as f64)).sqrt()
    } else {
        0.0
    };

    let median_guesses = percentile_sorted(&sorted_turns, 0.50);
    let p90_guesses = percentile_sorted(&sorted_turns, 0.90);
    let p99_guesses = percentile_sorted(&sorted_turns, 0.99);
    let max_guesses = *sorted_turns.last().unwrap_or(&0);

    let mut mean_candidates_by_turn = [0.0f64; MAX_TURNS];
    for t_idx in 0..MAX_TURNS {
        mean_candidates_by_turn[t_idx] = (sum_candidates[t_idx] as f64) / n_f64;
    }

    let amortized_us_per_puzzle = (total_time_ms * 1000.0) / n_f64;

    AlgorithmMetrics {
        algorithm: algo,
        algorithm_name: algo.display_name().to_string(),
        level: algo.level(),
        num_puzzles,
        wins_in_6,
        win_rate_6,
        unsolved_at_20,
        mean_guesses,
        std_dev_guesses,
        median_guesses,
        p90_guesses,
        p99_guesses,
        max_guesses,
        guess_histogram,
        mean_candidates_by_turn,
        total_time_ms,
        amortized_us_per_puzzle,
    }
}

/// Formats a single-line per-algorithm completion status strictly `<= 80` columns wide.
pub fn format_progress_line(alg_metrics: &AlgorithmMetrics) -> String {
    format!(
        "[Done] {:<27} | Win: {:>6.2}% | Mean: {:>5.3} | {:>7.1} ms",
        alg_metrics.algorithm_name,
        alg_metrics.win_rate_6,
        alg_metrics.mean_guesses,
        alg_metrics.total_time_ms
    )
}

/// Executes a complete benchmark across `config.algorithms` and returns [`BenchmarkResults`].
pub fn run_benchmark(
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    config: &BenchmarkConfig,
) -> BenchmarkResults {
    let target_ids = sample_targets(dict.len(), config.samples, config.seed);
    let num_targets = target_ids.len();

    let solver_config = SolverConfig {
        beam_width: config.beam_width,
        hard_mode: config.hard_mode,
        seed: config.seed,
    };

    let mut metrics = Vec::with_capacity(config.algorithms.len());
    let mut traces_by_algorithm = Vec::with_capacity(config.algorithms.len());

    for &algo in &config.algorithms {
        let start = Instant::now();

        let traces: Vec<PuzzleTrace> = if algo.is_deterministic() {
            run_deterministic_tree(algo, dict, matrix, tables, &solver_config, &target_ids)
        } else {
            target_ids
                .par_iter()
                .map(|&target_id| {
                    simulate_single_puzzle(
                        algo,
                        target_id,
                        dict,
                        matrix,
                        tables,
                        &solver_config,
                        false,
                    )
                })
                .collect()
        };

        let total_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        let alg_metrics = compute_algorithm_metrics(algo, &traces, total_time_ms);

        if config.show_progress {
            eprintln!("{}", format_progress_line(&alg_metrics));
        }

        metrics.push(alg_metrics);
        traces_by_algorithm.push(traces);
    }

    BenchmarkResults {
        hard_mode: config.hard_mode,
        beam_width: config.beam_width,
        seed: config.seed,
        num_targets,
        target_ids,
        metrics,
        traces_by_algorithm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::WordEntry;

    fn build_test_env(words: &[&str]) -> (Dictionary, PatternMatrix, SolverTables) {
        let mut sorted: Vec<String> = words.iter().map(|s| s.to_ascii_lowercase()).collect();
        sorted.sort();
        sorted.dedup();

        let n = sorted.len();
        let mut entries = Vec::with_capacity(n);
        let mut doc_counts = [0u32; 26];
        let mut pos_counts = [[0u32; 26]; 5];

        for w in &sorted {
            let b = w.as_bytes();
            let entry = WordEntry::from_ascii([b[0], b[1], b[2], b[3], b[4]]);
            for i in 0..5 {
                pos_counts[i][entry.bytes[i] as usize] += 1;
            }
            let mut mask = entry.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                doc_counts[c] += 1;
                mask &= mask - 1;
            }
            entries.push(entry);
        }

        let nf = n as f64;
        let mut doc_freq = [0.0; 26];
        for c in 0..26 {
            doc_freq[c] = (doc_counts[c] as f64) / nf;
        }
        let mut pos_freq = [[0.0; 26]; 5];
        for i in 0..5 {
            for c in 0..26 {
                pos_freq[i][c] = (pos_counts[i][c] as f64) / nf;
            }
        }
        let mut static_scores = Vec::with_capacity(n);
        for e in &entries {
            let mut s = 0.0;
            let mut mask = e.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                s += doc_freq[c];
                mask &= mask - 1;
            }
            for i in 0..5 {
                s += pos_freq[i][e.bytes[i] as usize];
            }
            static_scores.push(s);
        }

        let dict = Dictionary {
            words: entries,
            doc_freq,
            pos_freq,
            static_scores,
        };
        let matrix = PatternMatrix::new(&dict);
        let tables = SolverTables::new(dict.len());
        (dict, matrix, tables)
    }

    #[test]
    fn test_sample_targets_determinism_and_edge_cases() {
        let all = sample_targets(100, None, 42);
        assert_eq!(all.len(), 100);
        assert_eq!(all[0], 0);
        assert_eq!(all[99], 99);

        let over = sample_targets(50, Some(100), 42);
        assert_eq!(over.len(), 50);

        let empty = sample_targets(50, Some(0), 42);
        assert!(empty.is_empty());

        let s1 = sample_targets(1000, Some(25), 12345);
        let s2 = sample_targets(1000, Some(25), 12345);
        let s3 = sample_targets(1000, Some(25), 99999);
        assert_eq!(s1.len(), 25);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);

        // Verify strictly ascending and unique.
        for i in 1..s1.len() {
            assert!(s1[i - 1] < s1[i]);
        }
    }

    #[test]
    fn test_tree_traversal_matches_single_puzzle_simulation_exhaustively_and_sampled() {
        let word_list = [
            "abbey", "abide", "alert", "aloud", "audio", "babes", "baker", "bight", "crane",
            "crepe", "dight", "eager", "eerie", "elide", "erase", "fight", "geese", "gight",
            "hight", "jazzy", "light", "might", "night", "pight", "plumb", "pouch", "raise",
            "right", "salet", "scale", "serve", "sight", "slate", "speed", "spore", "steal",
            "steep", "tight", "trace", "wight", "zowie",
        ];
        let (dict, matrix, tables) = build_test_env(&word_list);

        for hard_mode in [false, true] {
            // Test both exhaustive (samples: None) and sampled (samples: Some(12)).
            // Critically, in sampled mode, the tree traversal must still filter `candidates`
            // against the FULL dictionary so its move choices match `simulate_single_puzzle`!
            for samples in [None, Some(12), Some(1)] {
                let bench_cfg = BenchmarkConfig {
                    algorithms: AlgorithmId::ALL.to_vec(),
                    samples,
                    seed: 77,
                    hard_mode,
                    beam_width: 10,
                    show_progress: true,
                };
                let results = run_benchmark(&dict, &matrix, &tables, &bench_cfg);
                assert_eq!(results.metrics.len(), 6);
                assert_eq!(results.traces_by_algorithm.len(), 6);
                for m in &results.metrics {
                    assert!(
                        format_progress_line(m).chars().count() <= 80,
                        "Progress line exceeded 80 columns: {}",
                        format_progress_line(m)
                    );
                }

                let solver_cfg = SolverConfig {
                    beam_width: 10,
                    hard_mode,
                    seed: 77,
                };

                for (alg_idx, &algo) in AlgorithmId::ALL.iter().enumerate() {
                    let traces = &results.traces_by_algorithm[alg_idx];
                    assert_eq!(traces.len(), results.target_ids.len());

                    for (t_idx, &target_id) in results.target_ids.iter().enumerate() {
                        let expected = simulate_single_puzzle(
                            algo,
                            target_id,
                            &dict,
                            &matrix,
                            &tables,
                            &solver_cfg,
                            false,
                        );
                        assert_eq!(
                            traces[t_idx], expected,
                            "Mismatch for {:?} (hard_mode={}, samples={:?}) on target {}",
                            algo, hard_mode, samples, expected.target_word
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_metrics_computation_and_empty_edge_cases() {
        let default_cfg = BenchmarkConfig::default();
        assert_eq!(default_cfg.algorithms.len(), 6);
        assert_eq!(default_cfg.samples, None);
        assert_eq!(default_cfg.seed, 42);

        // Empty traces edge case.
        let empty_m = compute_algorithm_metrics(AlgorithmId::Level5Entropy, &[], 5.0);
        assert_eq!(empty_m.num_puzzles, 0);
        assert_eq!(empty_m.win_rate_6, 0.0);
        assert_eq!(empty_m.std_dev_guesses, 0.0);

        // Synthetic traces including an unsolved puzzle at turn 20.
        let t1 = PuzzleTrace {
            target_id: 0,
            target_word: "salet".to_string(),
            algorithm: AlgorithmId::Level5Entropy,
            turns: 1,
            won_in_6: true,
            solved: true,
            guesses: vec![0],
            guess_words: vec!["salet".to_string()],
            patterns: vec![WIN_PATTERN],
            candidates_before_turn: vec![100],
        };
        let t2 = PuzzleTrace {
            target_id: 1,
            target_word: "tight".to_string(),
            algorithm: AlgorithmId::Level5Entropy,
            turns: 20,
            won_in_6: false,
            solved: false,
            guesses: vec![0; 20],
            guess_words: vec!["salet".to_string(); 20],
            patterns: vec![0; 20],
            candidates_before_turn: vec![100; 20],
        };

        // Single puzzle std_dev == 0.0.
        let single_m = compute_algorithm_metrics(AlgorithmId::Level5Entropy, &[t1.clone()], 2.0);
        assert_eq!(single_m.num_puzzles, 1);
        assert_eq!(single_m.std_dev_guesses, 0.0);
        assert_eq!(single_m.median_guesses, 1.0);

        // Two puzzles: 1 turn (won) and 20 turns (unsolved).
        let pair_m = compute_algorithm_metrics(AlgorithmId::Level5Entropy, &[t1, t2], 4.0);
        assert_eq!(pair_m.num_puzzles, 2);
        assert_eq!(pair_m.wins_in_6, 1);
        assert!((pair_m.win_rate_6 - 50.0).abs() < 1e-9);
        assert_eq!(pair_m.unsolved_at_20, 1);
        assert_eq!(pair_m.guess_histogram[1], 1);
        assert_eq!(pair_m.guess_histogram[0], 1);
        assert!((pair_m.mean_guesses - 10.5).abs() < 1e-9);
        assert!((pair_m.median_guesses - 10.5).abs() < 1e-9);
        assert_eq!(pair_m.max_guesses, 20);
        assert!((pair_m.mean_candidates_by_turn[0] - 100.0).abs() < 1e-9);
        // On turn 2, t1 is already solved (contributes 0) and t2 has 100 -> population mean = 50.0!
        assert!((pair_m.mean_candidates_by_turn[1] - 50.0).abs() < 1e-9);
    }

    #[test]
    fn test_empty_benchmark_samples_zero() {
        let word_list = ["salet", "crane", "trace", "slate"];
        let (dict, matrix, tables) = build_test_env(&word_list);
        let cfg = BenchmarkConfig {
            algorithms: vec![AlgorithmId::Level2StaticFreq, AlgorithmId::Level1Random],
            samples: Some(0),
            seed: 42,
            hard_mode: false,
            beam_width: 5,
            show_progress: false,
        };
        let res = run_benchmark(&dict, &matrix, &tables, &cfg);
        assert_eq!(res.num_targets, 0);
        assert!(res.target_ids.is_empty());
        assert_eq!(res.metrics[0].num_puzzles, 0);
    }
}
