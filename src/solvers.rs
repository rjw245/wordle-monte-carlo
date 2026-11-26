use crate::dictionary::{Dictionary, WordId};
use crate::engine::{HardModeConstraints, PatternMatrix, NUM_PATTERNS, WIN_PATTERN};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Threshold on `candidates.len()` below which the two-pass sparse bucket accumulator
/// (`O(2|C|)` with zero `memset`) is used instead of a 243-bucket scan.
const SPARSE_CANDIDATE_THRESHOLD: usize = 64;

/// Identifier for each of the 6 holistic Wordle-solving algorithms, ordered from
/// simplest (`Level1Random`) to most sophisticated (`Level6Lookahead`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AlgorithmId {
    Level1Random,
    Level2StaticFreq,
    Level3DynamicFreq,
    Level4Minimax,
    Level5Entropy,
    Level6Lookahead,
}

impl AlgorithmId {
    /// All 6 algorithms in ascending complexity order (Levels 1 through 6).
    pub const ALL: [AlgorithmId; 6] = [
        AlgorithmId::Level1Random,
        AlgorithmId::Level2StaticFreq,
        AlgorithmId::Level3DynamicFreq,
        AlgorithmId::Level4Minimax,
        AlgorithmId::Level5Entropy,
        AlgorithmId::Level6Lookahead,
    ];

    /// Numeric hierarchy level (`1..=6`).
    #[inline]
    pub const fn level(self) -> u8 {
        match self {
            AlgorithmId::Level1Random => 1,
            AlgorithmId::Level2StaticFreq => 2,
            AlgorithmId::Level3DynamicFreq => 3,
            AlgorithmId::Level4Minimax => 4,
            AlgorithmId::Level5Entropy => 5,
            AlgorithmId::Level6Lookahead => 6,
        }
    }

    /// Canonical CLI slug identifier.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            AlgorithmId::Level1Random => "random",
            AlgorithmId::Level2StaticFreq => "static-freq",
            AlgorithmId::Level3DynamicFreq => "dynamic-freq",
            AlgorithmId::Level4Minimax => "minimax",
            AlgorithmId::Level5Entropy => "entropy",
            AlgorithmId::Level6Lookahead => "lookahead",
        }
    }

    /// Human-readable display title for tables, charts, and TUI headers.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            AlgorithmId::Level1Random => "Lvl 1: Random Baseline",
            AlgorithmId::Level2StaticFreq => "Lvl 2: Static Frequency",
            AlgorithmId::Level3DynamicFreq => "Lvl 3: Dynamic Frequency",
            AlgorithmId::Level4Minimax => "Lvl 4: Minimax (Worst-Case)",
            AlgorithmId::Level5Entropy => "Lvl 5: Shannon Entropy",
            AlgorithmId::Level6Lookahead => "Lvl 6: 2-Step Lookahead",
        }
    }

    /// Concise 1-line mathematical explanation displayed in the interactive TUI pager.
    #[inline]
    pub const fn description(self) -> &'static str {
        match self {
            AlgorithmId::Level1Random => {
                "Uniformly samples from remaining candidates C: P(win) = 1 / |C|."
            }
            AlgorithmId::Level2StaticFreq => {
                "Ranks c in C by fixed whole-dictionary unique letter + positional frequencies."
            }
            AlgorithmId::Level3DynamicFreq => {
                "Recomputes unique letter + slot frequencies dynamically over remaining pool C."
            }
            AlgorithmId::Level4Minimax => {
                "Minimizes worst-case non-winning bucket size max_{p<242} |C_p| across allowed guesses."
            }
            AlgorithmId::Level5Entropy => {
                "Minimizes 1-step expected remaining turns 1 + sum_{p<242} (|C_p|/|C|) f(|C_p|)."
            }
            AlgorithmId::Level6Lookahead => {
                "2-step game-tree search minimizing exact Turn t + Turn t+1 expected remaining turns."
            }
        }
    }

    /// Column header describing the native metric displayed for this algorithm.
    #[inline]
    pub const fn metric_header(self) -> &'static str {
        match self {
            AlgorithmId::Level1Random => "Win Prob",
            AlgorithmId::Level2StaticFreq => "Static Freq",
            AlgorithmId::Level3DynamicFreq => "Dynamic Freq",
            AlgorithmId::Level4Minimax => "Max Bucket",
            AlgorithmId::Level5Entropy => "Exp. Turns",
            AlgorithmId::Level6Lookahead => "2-Step Turns",
        }
    }

    /// Returns `true` if the algorithm is purely deterministic (`false` for `Level1Random`).
    #[inline]
    pub const fn is_deterministic(self) -> bool {
        !matches!(self, AlgorithmId::Level1Random)
    }

    /// Parses a single algorithm token (level number `"1".."6"`, `"lvl1".."lvl6"`, or slug).
    pub fn from_token(token: &str) -> Result<Self, String> {
        let norm = token.trim().to_ascii_lowercase();
        match norm.as_str() {
            "1" | "lvl1" | "level1" | "random" => Ok(AlgorithmId::Level1Random),
            "2" | "lvl2" | "level2" | "static" | "static-freq" | "static_freq" => {
                Ok(AlgorithmId::Level2StaticFreq)
            }
            "3" | "lvl3" | "level3" | "dynamic" | "dynamic-freq" | "dynamic_freq" => {
                Ok(AlgorithmId::Level3DynamicFreq)
            }
            "4" | "lvl4" | "level4" | "minimax" => Ok(AlgorithmId::Level4Minimax),
            "5" | "lvl5" | "level5" | "entropy" | "shannon" => Ok(AlgorithmId::Level5Entropy),
            "6" | "lvl6" | "level6" | "lookahead" | "2-step" | "two-step" => {
                Ok(AlgorithmId::Level6Lookahead)
            }
            _ => Err(format!(
                "Unknown algorithm {:?}. Expected 1..6 or one of: random, static-freq, dynamic-freq, minimax, entropy, lookahead, all",
                token.trim()
            )),
        }
    }

    /// Parses a comma-separated list of algorithm tokens (or `"all"`) into a deduplicated
    /// list of [`AlgorithmId`]s preserving the user-specified order.
    pub fn parse_list(spec: &str) -> Result<Vec<Self>, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("Algorithm list cannot be empty".to_string());
        }
        if trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::ALL.to_vec());
        }

        let mut out = Vec::with_capacity(6);
        for part in trimmed.split(',') {
            let part_trimmed = part.trim();
            if part_trimmed.is_empty() {
                continue;
            }
            if part_trimmed.eq_ignore_ascii_case("all") {
                for alg in Self::ALL {
                    if !out.contains(&alg) {
                        out.push(alg);
                    }
                }
            } else {
                let alg = Self::from_token(part_trimmed)?;
                if !out.contains(&alg) {
                    out.push(alg);
                }
            }
        }

        if out.is_empty() {
            return Err("No valid algorithms specified".to_string());
        }
        Ok(out)
    }
}

/// Ranked guess recommendation with its native mathematical score and TUI display formatting.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredGuess {
    /// Identifier of the recommended guess word in [`Dictionary::words`].
    pub word_id: WordId,
    /// Native mathematical metric for this algorithm (e.g. win probability %, frequency score,
    /// worst-case bucket size, or expected remaining turns).
    pub raw_metric: f64,
    /// Human-readable formatted metric for TUI display (e.g. `"25.00%"`, `"2.891"`, `"12 max"`, `"2.89 turns"`).
    pub formatted_metric: String,
    /// `true` if `word_id` is a member of the remaining candidate pool `C`.
    pub is_candidate: bool,
}

/// Precomputed lookup tables of length `dict.len() + 1` eliminating runtime `log2()` calls
/// in Level 5 (Shannon Entropy) and Level 6 (2-Step Lookahead).
#[derive(Clone, Debug)]
pub struct SolverTables {
    /// `n_log2_n[n] = (n as f64) * (n as f64).log2()` for `n >= 1`, and `0.0` for `n == 0`.
    pub n_log2_n: Vec<f64>,
    /// `bucket_turn_cost[n] = (n as f64) * f(n)`, where `f(n)` is the expected number of
    /// additional turns needed to resolve a remaining candidate bucket of size `n`:
    /// - `f(0) = 0.0`
    /// - `f(1) = 1.0`
    /// - `f(2) = 1.5`
    /// - `f(n >= 3) = 1.0 + 0.43 * log2(n) + 0.015 * log2(n)^2`
    pub bucket_turn_cost: Vec<f64>,
}

impl SolverTables {
    /// Precomputes `n_log2_n` and `bucket_turn_cost` for bucket sizes `0..=max_n`.
    pub fn new(max_n: usize) -> Self {
        let mut n_log2_n = Vec::with_capacity(max_n + 1);
        let mut bucket_turn_cost = Vec::with_capacity(max_n + 1);

        for n in 0..=max_n {
            if n == 0 {
                n_log2_n.push(0.0);
                bucket_turn_cost.push(0.0);
            } else {
                let nf = n as f64;
                let log2_n = nf.log2();
                n_log2_n.push(nf * log2_n);

                let f_n = match n {
                    1 => 1.0,
                    2 => 1.5,
                    _ => 1.0 + 0.43 * log2_n + 0.015 * log2_n * log2_n,
                };
                bucket_turn_cost.push(nf * f_n);
            }
        }

        Self {
            n_log2_n,
            bucket_turn_cost,
        }
    }
}

/// Runtime configuration parameters shared across the solver hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolverConfig {
    /// First-step beam width `K` for Level 6 (`2-Step Lookahead`). Default: `30`.
    pub beam_width: usize,
    /// Whether official Wordle Hard Mode rules are enforced on guess selection.
    pub hard_mode: bool,
    /// Base RNG seed for Level 1 (`Random Baseline`). Default: `42`.
    pub seed: u64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            beam_width: 30,
            hard_mode: false,
            seed: 42,
        }
    }
}

/// Stack-allocated `O(1)` bitset for candidate membership (`WordId in 0..16,384`).
#[derive(Clone, Copy)]
struct CandidateBitset {
    bits: [u64; 256],
}

impl CandidateBitset {
    #[inline]
    fn from_slice(candidates: &[WordId]) -> Self {
        let mut bits = [0u64; 256];
        for &c in candidates {
            let idx = (c >> 6) as usize;
            let bit = c & 63;
            bits[idx] |= 1u64 << bit;
        }
        Self { bits }
    }

    #[inline(always)]
    fn contains(&self, word_id: WordId) -> bool {
        let idx = (word_id >> 6) as usize;
        let bit = word_id & 63;
        (self.bits[idx] & (1u64 << bit)) != 0
    }
}

// ============================================================================
// Unified Dispatch Entrypoints
// ============================================================================

/// Selects the single best move `WordId` for `algo` given the current board state.
#[allow(clippy::too_many_arguments)]
pub fn select_move(
    algo: AlgorithmId,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    constraints: &HardModeConstraints,
    config: &SolverConfig,
    turn: usize,
    puzzle_id: u64,
    parallel: bool,
) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    match algo {
        AlgorithmId::Level1Random => select_move_level1(candidates, config.seed, turn, puzzle_id),
        AlgorithmId::Level2StaticFreq => select_move_level2(dict, candidates),
        AlgorithmId::Level3DynamicFreq => select_move_level3(dict, candidates),
        AlgorithmId::Level4Minimax => {
            select_move_level4(matrix, candidates, allowed_guesses, parallel)
        }
        AlgorithmId::Level5Entropy => {
            select_move_level5(matrix, tables, candidates, allowed_guesses, parallel)
        }
        AlgorithmId::Level6Lookahead => select_move_level6(
            dict,
            matrix,
            tables,
            candidates,
            allowed_guesses,
            constraints,
            config,
            parallel,
        ),
    }
}

/// Computes the top `top_k` ranked guess recommendations for `algo` (used by the interactive TUI
/// and analysis tools). The first element `ranked[0].word_id` is guaranteed to match [`select_move`].
#[allow(clippy::too_many_arguments)]
pub fn rank_guesses(
    algo: AlgorithmId,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    constraints: &HardModeConstraints,
    config: &SolverConfig,
    turn: usize,
    puzzle_id: u64,
    top_k: usize,
    parallel: bool,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }
    match algo {
        AlgorithmId::Level1Random => {
            rank_guesses_level1(candidates, config.seed, turn, puzzle_id, top_k)
        }
        AlgorithmId::Level2StaticFreq => rank_guesses_level2(dict, candidates, top_k),
        AlgorithmId::Level3DynamicFreq => rank_guesses_level3(dict, candidates, top_k),
        AlgorithmId::Level4Minimax => {
            rank_guesses_level4(matrix, candidates, allowed_guesses, top_k, parallel)
        }
        AlgorithmId::Level5Entropy => {
            rank_guesses_level5(matrix, tables, candidates, allowed_guesses, top_k, parallel)
        }
        AlgorithmId::Level6Lookahead => rank_guesses_level6(
            dict,
            matrix,
            tables,
            candidates,
            allowed_guesses,
            constraints,
            config,
            top_k,
            parallel,
        ),
    }
}

// ============================================================================
// Level 1: Uniform Random Baseline
// ============================================================================

/// Constructs the deterministic per-puzzle, per-turn ChaCha8 RNG for Level 1.
#[inline]
fn level1_rng(seed: u64, puzzle_id: u64, turn: usize) -> ChaCha8Rng {
    let combined_seed = seed ^ (puzzle_id.wrapping_shl(16)) ^ (turn as u64);
    ChaCha8Rng::seed_from_u64(combined_seed)
}

/// Selects a single move uniformly at random from `candidates` using deterministic seeding.
#[inline]
pub fn select_move_level1(
    candidates: &[WordId],
    seed: u64,
    turn: usize,
    puzzle_id: u64,
) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    if candidates.len() == 1 {
        return candidates[0];
    }
    let mut rng = level1_rng(seed, puzzle_id, turn);
    let idx = rng.gen_range(0..candidates.len());
    candidates[idx]
}

/// Samples up to `top_k` distinct candidates uniformly at random for Level 1 TUI display.
/// The first sampled element is guaranteed to match [`select_move_level1`] for the same
/// `(seed, turn, puzzle_id)`.
pub fn rank_guesses_level1(
    candidates: &[WordId],
    seed: u64,
    turn: usize,
    puzzle_id: u64,
    top_k: usize,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let len = candidates.len();
    let k = top_k.min(len);
    let win_prob_pct = 100.0 / (len as f64);
    let formatted = format!("{:.2}%", win_prob_pct);

    if len == 1 {
        return vec![ScoredGuess {
            word_id: candidates[0],
            raw_metric: 100.0,
            formatted_metric: formatted,
            is_candidate: true,
        }];
    }

    let mut rng = level1_rng(seed, puzzle_id, turn);
    // Partial Fisher-Yates shuffle on indices 0..len so that step 0 calls
    // `rng.gen_range(0..len)`, matching `select_move_level1` identically.
    let mut pool: Vec<WordId> = candidates.to_vec();
    let mut out = Vec::with_capacity(k);

    for i in 0..k {
        let pick_offset = rng.gen_range(0..(len - i));
        let picked_idx = i + pick_offset;
        pool.swap(i, picked_idx);
        out.push(ScoredGuess {
            word_id: pool[i],
            raw_metric: win_prob_pct,
            formatted_metric: formatted.clone(),
            is_candidate: true,
        });
    }

    out
}

// ============================================================================
// Level 2: Static Corpus Frequency
// ============================================================================

/// Ordering comparator for higher-is-better `f64` scores, breaking ties by ascending `WordId`.
#[inline]
fn cmp_score_desc_word_asc(score_a: f64, word_a: WordId, score_b: f64, word_b: WordId) -> Ordering {
    score_b
        .total_cmp(&score_a)
        .then_with(|| word_a.cmp(&word_b))
}

/// Selects the remaining candidate `w in candidates` with the highest precomputed
/// whole-dictionary static frequency score `dict.static_scores[w]`.
#[inline]
pub fn select_move_level2(dict: &Dictionary, candidates: &[WordId]) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    let mut best_word = candidates[0];
    let mut best_score = dict.static_scores[best_word as usize];

    for &w in &candidates[1..] {
        let s = dict.static_scores[w as usize];
        if cmp_score_desc_word_asc(s, w, best_score, best_word) == Ordering::Less {
            best_score = s;
            best_word = w;
        }
    }

    best_word
}

/// Returns the top `top_k` candidates ranked descending by Level 2 static frequency score.
pub fn rank_guesses_level2(
    dict: &Dictionary,
    candidates: &[WordId],
    top_k: usize,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut scored: Vec<(WordId, f64)> = candidates
        .iter()
        .map(|&w| (w, dict.static_scores[w as usize]))
        .collect();

    let k = top_k.min(scored.len());
    if k < scored.len() {
        scored.select_nth_unstable_by(k - 1, |&(wa, sa), &(wb, sb)| {
            cmp_score_desc_word_asc(sa, wa, sb, wb)
        });
        scored.truncate(k);
    }
    scored.sort_unstable_by(|&(wa, sa), &(wb, sb)| cmp_score_desc_word_asc(sa, wa, sb, wb));

    scored
        .into_iter()
        .map(|(word_id, raw_metric)| ScoredGuess {
            word_id,
            raw_metric,
            formatted_metric: format!("{:.3}", raw_metric),
            is_candidate: true,
        })
        .collect()
}

// ============================================================================
// Level 3: Dynamic Remaining-Pool Frequency
// ============================================================================

/// Computes dynamic document frequencies `rem_doc_freq[26]` and positional frequencies
/// `rem_pos_freq[5][26]` across the current `candidates` pool in `O(|C|)`.
#[inline]
fn compute_dynamic_frequencies(
    dict: &Dictionary,
    candidates: &[WordId],
) -> ([f64; 26], [[f64; 26]; 5]) {
    let mut doc_counts = [0u32; 26];
    let mut pos_counts = [[0u32; 26]; 5];

    for &w in candidates {
        let entry = &dict.words[w as usize];
        for i in 0..5 {
            pos_counts[i][entry.bytes[i] as usize] += 1;
        }
        let mut mask = entry.letter_mask;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            doc_counts[c] += 1;
            mask &= mask - 1;
        }
    }

    let inv_len = 1.0 / (candidates.len() as f64);
    let mut rem_doc_freq = [0.0f64; 26];
    for c in 0..26 {
        rem_doc_freq[c] = (doc_counts[c] as f64) * inv_len;
    }

    let mut rem_pos_freq = [[0.0f64; 26]; 5];
    for i in 0..5 {
        for c in 0..26 {
            rem_pos_freq[i][c] = (pos_counts[i][c] as f64) * inv_len;
        }
    }

    (rem_doc_freq, rem_pos_freq)
}

/// Scores a single word under the dynamic remaining-pool frequency tables.
#[inline]
fn score_word_dynamic(
    dict: &Dictionary,
    word_id: WordId,
    rem_doc_freq: &[f64; 26],
    rem_pos_freq: &[[f64; 26]; 5],
) -> f64 {
    let entry = &dict.words[word_id as usize];
    let mut score = 0.0f64;
    let mut mask = entry.letter_mask;
    while mask != 0 {
        let c = mask.trailing_zeros() as usize;
        score += rem_doc_freq[c];
        mask &= mask - 1;
    }
    for i in 0..5 {
        score += rem_pos_freq[i][entry.bytes[i] as usize];
    }
    score
}

/// Selects the remaining candidate `w in candidates` with the highest dynamic frequency score.
pub fn select_move_level3(dict: &Dictionary, candidates: &[WordId]) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    if candidates.len() == 1 {
        return candidates[0];
    }

    let (rem_doc_freq, rem_pos_freq) = compute_dynamic_frequencies(dict, candidates);

    let mut best_word = candidates[0];
    let mut best_score = score_word_dynamic(dict, best_word, &rem_doc_freq, &rem_pos_freq);

    for &w in &candidates[1..] {
        let s = score_word_dynamic(dict, w, &rem_doc_freq, &rem_pos_freq);
        if cmp_score_desc_word_asc(s, w, best_score, best_word) == Ordering::Less {
            best_score = s;
            best_word = w;
        }
    }

    best_word
}

/// Returns the top `top_k` candidates ranked descending by Level 3 dynamic frequency score.
pub fn rank_guesses_level3(
    dict: &Dictionary,
    candidates: &[WordId],
    top_k: usize,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let (rem_doc_freq, rem_pos_freq) = compute_dynamic_frequencies(dict, candidates);

    let mut scored: Vec<(WordId, f64)> = candidates
        .iter()
        .map(|&w| (w, score_word_dynamic(dict, w, &rem_doc_freq, &rem_pos_freq)))
        .collect();

    let k = top_k.min(scored.len());
    if k < scored.len() {
        scored.select_nth_unstable_by(k - 1, |&(wa, sa), &(wb, sb)| {
            cmp_score_desc_word_asc(sa, wa, sb, wb)
        });
        scored.truncate(k);
    }
    scored.sort_unstable_by(|&(wa, sa), &(wb, sb)| cmp_score_desc_word_asc(sa, wa, sb, wb));

    scored
        .into_iter()
        .map(|(word_id, raw_metric)| ScoredGuess {
            word_id,
            raw_metric,
            formatted_metric: format!("{:.3}", raw_metric),
            is_candidate: true,
        })
        .collect()
}

// ============================================================================
// Level 4: 1-Step Minimax / Worst-Case Partition
// ============================================================================

/// Total-order comparison key for Level 4 Minimax:
/// `(no_progress, max_bucket, !is_candidate, sum_non_winning_squares, word_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MinimaxKey {
    /// Strict Progress Guard: `true` if `g not in C` and `max_bucket(g) == |C|`.
    /// Since `false < true`, no-progress probes are strictly rejected in favor of any valid move.
    no_progress: bool,
    /// Worst-case non-winning bucket size `max_{p in 0..242} n_p`.
    max_bucket: u16,
    /// `true` if `g not in C`, preferring candidates `g in C` (`false < true`) on ties.
    not_candidate: bool,
    /// Secondary partition uniformity tie-breaker `sum_{p=0..241} n_p^2`.
    sum_non_winning_squares: u64,
    /// Final deterministic tie-breaker.
    word_id: WordId,
}

impl MinimaxKey {
    const WORST: Self = Self {
        no_progress: true,
        max_bucket: u16::MAX,
        not_candidate: true,
        sum_non_winning_squares: u64::MAX,
        word_id: u16::MAX,
    };
}

/// Evaluates `MinimaxKey` for a single guess `g` using the two-pass sparse accumulator
/// when `|C| < 64` or a 243-element array scan when `|C| >= 64`.
#[inline]
fn eval_minimax_key(
    g: WordId,
    row: &[u8],
    candidates: &[WordId],
    candidate_set: &CandidateBitset,
    sparse_counts: &mut [u16; NUM_PATTERNS],
) -> MinimaxKey {
    let mut max_bucket = 0u16;
    let mut sum_sq = 0u64;

    if candidates.len() < SPARSE_CANDIDATE_THRESHOLD {
        // Pass 1: Increment bucket counts for each candidate.
        for &c in candidates {
            sparse_counts[row[c as usize] as usize] += 1;
        }
        // Pass 2: Read and zero non-empty buckets in O(2|C|) without memset.
        for &c in candidates {
            let p = row[c as usize] as usize;
            let n = sparse_counts[p];
            if n > 0 {
                sparse_counts[p] = 0;
                if p < (WIN_PATTERN as usize) {
                    if n > max_bucket {
                        max_bucket = n;
                    }
                    let n64 = n as u64;
                    sum_sq += n64 * n64;
                }
            }
        }
    } else {
        let mut counts = [0u16; NUM_PATTERNS];
        for &c in candidates {
            counts[row[c as usize] as usize] += 1;
        }
        for &n in &counts[..(WIN_PATTERN as usize)] {
            if n > 0 {
                if n > max_bucket {
                    max_bucket = n;
                }
                let n64 = n as u64;
                sum_sq += n64 * n64;
            }
        }
    }

    let is_candidate = candidate_set.contains(g);
    let no_progress = !is_candidate && (max_bucket as usize == candidates.len());

    MinimaxKey {
        no_progress,
        max_bucket,
        not_candidate: !is_candidate,
        sum_non_winning_squares: sum_sq,
        word_id: g,
    }
}

/// Selects the optimal Level 4 Minimax move across `allowed_guesses`.
pub fn select_move_level4(
    matrix: &PatternMatrix,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    parallel: bool,
) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    // Fast path for |C| <= 2:
    // - |C| == 1: candidates[0] achieves max_bucket = 0, is_candidate = true.
    // - |C| == 2: both candidates achieve max_bucket = 1, is_candidate = true, sum_sq = 1,
    //   strictly beating all probes (!is_candidate = true), and tie-break picks min WordId.
    if candidates.len() == 1 {
        return candidates[0];
    }
    if candidates.len() == 2 {
        return candidates[0].min(candidates[1]);
    }
    if allowed_guesses.is_empty() {
        return candidates[0];
    }

    let candidate_set = CandidateBitset::from_slice(candidates);

    let best_key = if parallel {
        allowed_guesses
            .par_iter()
            .fold(
                || (MinimaxKey::WORST, [0u16; NUM_PATTERNS]),
                |(mut best, mut sparse_counts), &g| {
                    let key = eval_minimax_key(
                        g,
                        matrix.row(g),
                        candidates,
                        &candidate_set,
                        &mut sparse_counts,
                    );
                    if key < best {
                        best = key;
                    }
                    (best, sparse_counts)
                },
            )
            .map(|(best, _)| best)
            .reduce(|| MinimaxKey::WORST, |a, b| a.min(b))
    } else {
        let mut sparse_counts = [0u16; NUM_PATTERNS];
        let mut best = MinimaxKey::WORST;
        for &g in allowed_guesses {
            let key = eval_minimax_key(
                g,
                matrix.row(g),
                candidates,
                &candidate_set,
                &mut sparse_counts,
            );
            if key < best {
                best = key;
            }
        }
        best
    };

    best_key.word_id
}

/// Returns the top `top_k` guesses ranked by Level 4 Minimax key.
pub fn rank_guesses_level4(
    matrix: &PatternMatrix,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    top_k: usize,
    parallel: bool,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || allowed_guesses.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let candidate_set = CandidateBitset::from_slice(candidates);

    let mut keys: Vec<MinimaxKey> = if parallel {
        allowed_guesses
            .par_iter()
            .map_init(
                || [0u16; NUM_PATTERNS],
                |sparse_counts, &g| {
                    eval_minimax_key(
                        g,
                        matrix.row(g),
                        candidates,
                        &candidate_set,
                        sparse_counts,
                    )
                },
            )
            .collect()
    } else {
        let mut sparse_counts = [0u16; NUM_PATTERNS];
        allowed_guesses
            .iter()
            .map(|&g| {
                eval_minimax_key(
                    g,
                    matrix.row(g),
                    candidates,
                    &candidate_set,
                    &mut sparse_counts,
                )
            })
            .collect()
    };

    let k = top_k.min(keys.len());
    if k < keys.len() {
        keys.select_nth_unstable(k - 1);
        keys.truncate(k);
    }
    keys.sort_unstable();

    keys.into_iter()
        .map(|key| ScoredGuess {
            word_id: key.word_id,
            raw_metric: key.max_bucket as f64,
            formatted_metric: format!("{} max", key.max_bucket),
            is_candidate: !key.not_candidate,
        })
        .collect()
}

// ============================================================================
// Level 5: 1-Step Shannon Entropy / Expected Remaining Turns
// ============================================================================

/// Total-order comparison key for Level 5 (Expected Remaining Turns + Shannon Entropy tie-breaker).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntropyKey {
    /// Strict Progress Guard: `true` if `g not in C` and `max_bucket(g) == |C|`.
    no_progress: bool,
    /// `1.0 + sum_{p=0..241} BUCKET_TURN_COST[n_p] / |C|`.
    expected_turns: f64,
    /// Negative Shannon entropy `-H(g)` (or equivalently `sum_{p=0..242} n_log2_n[n_p]`) so smaller is higher entropy.
    neg_entropy: f64,
    /// `true` if `g not in C`, preferring candidates `g in C` (`false < true`).
    not_candidate: bool,
    /// Final deterministic tie-breaker.
    word_id: WordId,
}

impl EntropyKey {
    const WORST: Self = Self {
        no_progress: true,
        expected_turns: f64::INFINITY,
        neg_entropy: f64::INFINITY,
        not_candidate: true,
        word_id: u16::MAX,
    };
}

impl PartialEq for EntropyKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for EntropyKey {}

impl PartialOrd for EntropyKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EntropyKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.no_progress
            .cmp(&other.no_progress)
            .then_with(|| self.expected_turns.total_cmp(&other.expected_turns))
            .then_with(|| self.neg_entropy.total_cmp(&other.neg_entropy))
            .then_with(|| self.not_candidate.cmp(&other.not_candidate))
            .then_with(|| self.word_id.cmp(&other.word_id))
    }
}

/// Evaluates `EntropyKey` for a single guess `g` using precomputed `SolverTables` and
/// the two-pass sparse accumulator when `|C| < 64`.
#[inline]
fn eval_entropy_key(
    g: WordId,
    row: &[u8],
    tables: &SolverTables,
    candidates: &[WordId],
    inv_c_len: f64,
    log2_c_len: f64,
    candidate_set: &CandidateBitset,
    sparse_counts: &mut [u16; NUM_PATTERNS],
) -> EntropyKey {
    let mut sum_turn_cost = 0.0f64;
    let mut sum_n_log2_n = 0.0f64;
    let mut max_bucket = 0u16;

    if candidates.len() < SPARSE_CANDIDATE_THRESHOLD {
        for &c in candidates {
            sparse_counts[row[c as usize] as usize] += 1;
        }
        for &c in candidates {
            let p = row[c as usize] as usize;
            let n = sparse_counts[p];
            if n > 0 {
                sparse_counts[p] = 0;
                let nu = n as usize;
                sum_n_log2_n += tables.n_log2_n[nu];
                if p < (WIN_PATTERN as usize) {
                    if n > max_bucket {
                        max_bucket = n;
                    }
                    sum_turn_cost += tables.bucket_turn_cost[nu];
                }
            }
        }
    } else {
        let mut counts = [0u16; NUM_PATTERNS];
        for &c in candidates {
            counts[row[c as usize] as usize] += 1;
        }
        for &n in &counts[..(WIN_PATTERN as usize)] {
            if n > 0 {
                if n > max_bucket {
                    max_bucket = n;
                }
                let nu = n as usize;
                sum_turn_cost += tables.bucket_turn_cost[nu];
                sum_n_log2_n += tables.n_log2_n[nu];
            }
        }
        // Note: counts[WIN_PATTERN] is 0 or 1, and tables.n_log2_n[0] == tables.n_log2_n[1] == 0.0.
    }

    let is_candidate = candidate_set.contains(g);
    let no_progress = !is_candidate && (max_bucket as usize == candidates.len());
    let expected_turns = 1.0 + sum_turn_cost * inv_c_len;
    let entropy = log2_c_len - sum_n_log2_n * inv_c_len;

    EntropyKey {
        no_progress,
        expected_turns,
        neg_entropy: -entropy,
        not_candidate: !is_candidate,
        word_id: g,
    }
}

/// Computes `EntropyKey` for all `allowed_guesses`.
fn compute_all_entropy_keys(
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    candidate_set: &CandidateBitset,
    parallel: bool,
) -> Vec<EntropyKey> {
    let c_len = candidates.len() as f64;
    let inv_c_len = 1.0 / c_len;
    let log2_c_len = c_len.log2();

    if parallel {
        allowed_guesses
            .par_iter()
            .map_init(
                || [0u16; NUM_PATTERNS],
                |sparse_counts, &g| {
                    eval_entropy_key(
                        g,
                        matrix.row(g),
                        tables,
                        candidates,
                        inv_c_len,
                        log2_c_len,
                        candidate_set,
                        sparse_counts,
                    )
                },
            )
            .collect()
    } else {
        let mut sparse_counts = [0u16; NUM_PATTERNS];
        allowed_guesses
            .iter()
            .map(|&g| {
                eval_entropy_key(
                    g,
                    matrix.row(g),
                    tables,
                    candidates,
                    inv_c_len,
                    log2_c_len,
                    candidate_set,
                    &mut sparse_counts,
                )
            })
            .collect()
    }
}

/// Selects the optimal Level 5 (1-Step Shannon Entropy / Expected Turns) move across `allowed_guesses`.
pub fn select_move_level5(
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    parallel: bool,
) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    // Fast path for |C| <= 2:
    // - |C| == 1: candidates[0] has expected_turns = 1.0 (unique optimum).
    // - |C| == 2: both candidates achieve expected_turns = 1.5, H = 1.0 bit, is_candidate = true,
    //   strictly beating any probe (expected_turns >= 2.0), and tie-break picks min WordId.
    if candidates.len() == 1 {
        return candidates[0];
    }
    if candidates.len() == 2 {
        return candidates[0].min(candidates[1]);
    }
    if allowed_guesses.is_empty() {
        return candidates[0];
    }

    let candidate_set = CandidateBitset::from_slice(candidates);
    let c_len = candidates.len() as f64;
    let inv_c_len = 1.0 / c_len;
    let log2_c_len = c_len.log2();

    let best_key = if parallel {
        allowed_guesses
            .par_iter()
            .fold(
                || (EntropyKey::WORST, [0u16; NUM_PATTERNS]),
                |(mut best, mut sparse_counts), &g| {
                    let key = eval_entropy_key(
                        g,
                        matrix.row(g),
                        tables,
                        candidates,
                        inv_c_len,
                        log2_c_len,
                        &candidate_set,
                        &mut sparse_counts,
                    );
                    if key < best {
                        best = key;
                    }
                    (best, sparse_counts)
                },
            )
            .map(|(best, _)| best)
            .reduce(|| EntropyKey::WORST, |a, b| a.min(b))
    } else {
        let mut sparse_counts = [0u16; NUM_PATTERNS];
        let mut best = EntropyKey::WORST;
        for &g in allowed_guesses {
            let key = eval_entropy_key(
                g,
                matrix.row(g),
                tables,
                candidates,
                inv_c_len,
                log2_c_len,
                &candidate_set,
                &mut sparse_counts,
            );
            if key < best {
                best = key;
            }
        }
        best
    };

    best_key.word_id
}

/// Returns the top `top_k` guesses ranked by Level 5 Expected Remaining Turns.
pub fn rank_guesses_level5(
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    top_k: usize,
    parallel: bool,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || allowed_guesses.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let candidate_set = CandidateBitset::from_slice(candidates);
    let mut keys = compute_all_entropy_keys(
        matrix,
        tables,
        candidates,
        allowed_guesses,
        &candidate_set,
        parallel,
    );

    let k = top_k.min(keys.len());
    if k < keys.len() {
        keys.select_nth_unstable(k - 1);
        keys.truncate(k);
    }
    keys.sort_unstable();

    keys.into_iter()
        .map(|key| ScoredGuess {
            word_id: key.word_id,
            raw_metric: key.expected_turns,
            formatted_metric: format!("{:.2} turns", key.expected_turns),
            is_candidate: !key.not_candidate,
        })
        .collect()
}

// ============================================================================
// Level 6: 2-Step Lookahead Game-Tree Search
// ============================================================================

/// Contiguous packed slice descriptor for a single `(g1, p1)` bucket with `|C_{p1}| >= 3`.
#[derive(Clone, Copy)]
struct BucketSlice {
    /// Index of the parent first-step candidate `g1` in the beam (`0..beam.len()`).
    beam_idx: u16,
    /// First-step feedback pattern `p1 in 0..242` (retained per Section 5.2 specification).
    #[allow(dead_code)]
    p1: u8,
    /// Start index in `packed_c`.
    start: u32,
    /// End index (exclusive) in `packed_c`.
    end: u32,
    /// Cumulative Hard Mode constraints on Turn `t+1` after observing `(g1, p1)`.
    branch_hard_constraints: HardModeConstraints,
}

/// Total-order comparison key for Level 6 (2-Step Lookahead Expected Turns).
#[derive(Clone, Copy, Debug)]
struct LookaheadKey {
    no_progress: bool,
    expected_2step_turns: f64,
    not_candidate: bool,
    l5_expected_turns: f64,
    neg_entropy: f64,
    word_id: WordId,
}

impl PartialEq for LookaheadKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for LookaheadKey {}

impl PartialOrd for LookaheadKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LookaheadKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.no_progress
            .cmp(&other.no_progress)
            .then_with(|| {
                self.expected_2step_turns
                    .total_cmp(&other.expected_2step_turns)
            })
            .then_with(|| self.l5_expected_turns.total_cmp(&other.l5_expected_turns))
            .then_with(|| self.neg_entropy.total_cmp(&other.neg_entropy))
            .then_with(|| self.not_candidate.cmp(&other.not_candidate))
            .then_with(|| self.word_id.cmp(&other.word_id))
    }
}

/// Evaluates `row_g2` on a packed bucket `sub_candidates` (`|C_{p1}| >= 3`), returning
/// `Some(sum_{p2=0..241} BUCKET_TURN_COST[n_{p1,p2}(g2)])` if `g2` passes the Strict Progress Guard
/// (`max_sub_bucket < sub_candidates.len()`), or `None` if rejected.
#[inline(always)]
fn eval_second_step_bucket_cost(
    row_g2: &[u8],
    sub_candidates: &[WordId],
    tables: &SolverTables,
    sparse_counts: &mut [u16; NUM_PATTERNS],
) -> Option<f64> {
    let bucket_len = sub_candidates.len();

    // Ultra-fast register path for the most common bucket size |C_{p1}| == 3:
    // Avoids touching `sparse_counts` or `tables` altogether!
    if bucket_len == 3 {
        let p0 = row_g2[sub_candidates[0] as usize];
        let p1 = row_g2[sub_candidates[1] as usize];
        let p2 = row_g2[sub_candidates[2] as usize];

        if p0 == WIN_PATTERN {
            // g2 == sub_candidates[0]: remaining two are p1, p2 (< 242).
            return Some(if p1 == p2 { 3.0 } else { 2.0 });
        } else if p1 == WIN_PATTERN {
            // g2 == sub_candidates[1]: remaining two are p0, p2 (< 242).
            return Some(if p0 == p2 { 3.0 } else { 2.0 });
        } else if p2 == WIN_PATTERN {
            // g2 == sub_candidates[2]: remaining two are p0, p1 (< 242).
            return Some(if p0 == p1 { 3.0 } else { 2.0 });
        } else {
            // g2 is not in this 3-word bucket:
            if p0 == p1 && p1 == p2 {
                // All 3 candidates land in the same non-winning bucket -> Strict Progress Guard rejects!
                return None;
            } else if p0 == p1 || p0 == p2 || p1 == p2 {
                // One bucket of size 2 (cost 3.0) + one bucket of size 1 (cost 1.0) = 4.0.
                return Some(4.0);
            } else {
                // Three buckets of size 1 (cost 1.0 each) = 3.0.
                return Some(3.0);
            }
        }
    }

    if bucket_len < SPARSE_CANDIDATE_THRESHOLD {
        for &c in sub_candidates {
            sparse_counts[row_g2[c as usize] as usize] += 1;
        }
        let mut max_sub_bucket = 0u16;
        let mut cost = 0.0f64;
        for &c in sub_candidates {
            let p2 = row_g2[c as usize] as usize;
            let n = sparse_counts[p2];
            if n > 0 {
                sparse_counts[p2] = 0;
                if p2 < (WIN_PATTERN as usize) {
                    if n > max_sub_bucket {
                        max_sub_bucket = n;
                    }
                    cost += tables.bucket_turn_cost[n as usize];
                }
            }
        }
        if (max_sub_bucket as usize) == bucket_len {
            None
        } else {
            Some(cost)
        }
    } else {
        let mut counts = [0u16; NUM_PATTERNS];
        for &c in sub_candidates {
            counts[row_g2[c as usize] as usize] += 1;
        }
        let mut max_sub_bucket = 0u16;
        let mut cost = 0.0f64;
        for &n in &counts[..(WIN_PATTERN as usize)] {
            if n > 0 {
                if n > max_sub_bucket {
                    max_sub_bucket = n;
                }
                cost += tables.bucket_turn_cost[n as usize];
            }
        }
        if (max_sub_bucket as usize) == bucket_len {
            None
        } else {
            Some(cost)
        }
    }
}

/// Evaluates the Level 6 2-Step Lookahead beam and returns sorted `LookaheadKey`s.
#[allow(clippy::too_many_arguments)]
fn evaluate_level6_beam(
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    constraints: &HardModeConstraints,
    config: &SolverConfig,
    min_beam_size: usize,
    parallel: bool,
) -> Vec<LookaheadKey> {
    let candidate_set = CandidateBitset::from_slice(candidates);

    // Step 1: Compute Level 5 keys across all allowed_guesses.
    let mut l5_keys = compute_all_entropy_keys(
        matrix,
        tables,
        candidates,
        allowed_guesses,
        &candidate_set,
        parallel,
    );

    // Extract the top min(5, |C|) candidates from C (ranked by Level 5) to guarantee their inclusion.
    let mut candidate_l5_keys: Vec<EntropyKey> = l5_keys
        .iter()
        .copied()
        .filter(|k| !k.not_candidate)
        .collect();
    let top_c_count = 5.min(candidate_l5_keys.len());
    if top_c_count < candidate_l5_keys.len() {
        candidate_l5_keys.select_nth_unstable(top_c_count - 1);
        candidate_l5_keys.truncate(top_c_count);
    }
    candidate_l5_keys.sort_unstable();

    // Select the top K = max(beam_width, min_beam_size) overall guesses from allowed_guesses.
    let k = config
        .beam_width
        .max(min_beam_size)
        .max(1)
        .min(l5_keys.len());
    if k < l5_keys.len() {
        l5_keys.select_nth_unstable(k - 1);
        l5_keys.truncate(k);
    }
    l5_keys.sort_unstable();

    // Build deduplicated beam: top K overall valid guesses + top min(5, |C|) candidates from C.
    let mut beam: Vec<EntropyKey> = Vec::with_capacity(k + top_c_count);
    for key in l5_keys {
        if !key.no_progress || beam.is_empty() {
            beam.push(key);
        }
    }
    for c_key in candidate_l5_keys {
        if !beam.iter().any(|b| b.word_id == c_key.word_id) {
            beam.push(c_key);
        }
    }

    // Step 2: Contiguous Bucket Packing across the entire beam!
    // For each g1 in the beam, partition C into 243 buckets:
    // - p1 == 242: 0 additional turns.
    // - p1 < 242 with |C_{p1}| == 1: 1.0 * 1 = 1.0 weighted additional turn.
    // - p1 < 242 with |C_{p1}| == 2: 1.5 * 2 = 3.0 weighted additional turns.
    // - p1 < 242 with |C_{p1}| >= 3: pack C_{p1} into `packed_c` and push `BucketSlice`.
    let mut base_weighted_turns = vec![0.0f64; beam.len()];
    let mut packed_c: Vec<WordId> = Vec::new();
    let mut bucket_slices: Vec<BucketSlice> = Vec::new();

    // Reusable per-pattern staging buffers to avoid 243 Vec allocations per beam item.
    let mut counts = [0u16; NUM_PATTERNS];
    let mut offsets = [0u32; NUM_PATTERNS + 1];
    let mut cursor = [0u32; NUM_PATTERNS];
    let mut staged = vec![0 as WordId; candidates.len()];

    for (beam_idx, beam_key) in beam.iter().enumerate() {
        if beam_key.no_progress {
            continue;
        }
        let g1 = beam_key.word_id;
        let row_g1 = matrix.row(g1);
        let g1_bytes = &dict.words[g1 as usize].bytes;

        counts.fill(0);
        for &c in candidates {
            counts[row_g1[c as usize] as usize] += 1;
        }

        let mut running = 0u32;
        for p in 0..NUM_PATTERNS {
            offsets[p] = running;
            cursor[p] = running;
            running += counts[p] as u32;
        }
        offsets[NUM_PATTERNS] = running;

        for &c in candidates {
            let p = row_g1[c as usize] as usize;
            let pos = cursor[p] as usize;
            staged[pos] = c;
            cursor[p] += 1;
        }

        let mut exact_small_turns = 0.0f64;
        for p1 in 0..(WIN_PATTERN as usize) {
            let n = counts[p1];
            match n {
                0 => {}
                1 => {
                    exact_small_turns += 1.0;
                }
                2 => {
                    exact_small_turns += 3.0;
                }
                _ => {
                    let s_start = offsets[p1] as usize;
                    let s_end = offsets[p1 + 1] as usize;
                    let packed_start = packed_c.len() as u32;
                    packed_c.extend_from_slice(&staged[s_start..s_end]);
                    let packed_end = packed_c.len() as u32;

                    let branch_hard_constraints = if config.hard_mode {
                        constraints.updated(g1_bytes, p1 as u8)
                    } else {
                        HardModeConstraints::new()
                    };

                    bucket_slices.push(BucketSlice {
                        beam_idx: beam_idx as u16,
                        p1: p1 as u8,
                        start: packed_start,
                        end: packed_end,
                        branch_hard_constraints,
                    });
                }
            }
        }

        base_weighted_turns[beam_idx] = exact_small_turns;
    }

    // Step 3: Loop-Interchanged Second-Step Optimization!
    // Put `g2 in allowed_guesses` on the outside so `row_g2 = matrix.row(g2)` (14.85 KB) is loaded
    // into L1 cache ONCE and evaluated across all `bucket_slices`.
    if !bucket_slices.is_empty() {
        let num_buckets = bucket_slices.len();
        let hard_mode = config.hard_mode;

        let min_raw_cost_per_bucket: Vec<f64> = if parallel {
            allowed_guesses
                .par_iter()
                .fold(
                    || (vec![f64::INFINITY; num_buckets], [0u16; NUM_PATTERNS]),
                    |(mut min_costs, mut sparse_counts), &g2| {
                        let row_g2 = matrix.row(g2);
                        let word_g2 = &dict.words[g2 as usize];

                        for (b_idx, bucket) in bucket_slices.iter().enumerate() {
                            if hard_mode && !bucket.branch_hard_constraints.is_satisfied_by(word_g2)
                            {
                                continue;
                            }
                            let sub = &packed_c[(bucket.start as usize)..(bucket.end as usize)];
                            if let Some(cost) = eval_second_step_bucket_cost(
                                row_g2,
                                sub,
                                tables,
                                &mut sparse_counts,
                            ) {
                                if cost < min_costs[b_idx] {
                                    min_costs[b_idx] = cost;
                                }
                            }
                        }
                        (min_costs, sparse_counts)
                    },
                )
                .map(|(min_costs, _)| min_costs)
                .reduce(
                    || vec![f64::INFINITY; num_buckets],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.into_iter()) {
                            if y < *x {
                                *x = y;
                            }
                        }
                        a
                    },
                )
        } else {
            let mut min_costs = vec![f64::INFINITY; num_buckets];
            let mut sparse_counts = [0u16; NUM_PATTERNS];

            for &g2 in allowed_guesses {
                let row_g2 = matrix.row(g2);
                let word_g2 = &dict.words[g2 as usize];

                for (b_idx, bucket) in bucket_slices.iter().enumerate() {
                    if hard_mode && !bucket.branch_hard_constraints.is_satisfied_by(word_g2) {
                        continue;
                    }
                    let sub = &packed_c[(bucket.start as usize)..(bucket.end as usize)];
                    if let Some(cost) =
                        eval_second_step_bucket_cost(row_g2, sub, tables, &mut sparse_counts)
                    {
                        if cost < min_costs[b_idx] {
                            min_costs[b_idx] = cost;
                        }
                    }
                }
            }
            min_costs
        };

        // Accumulate |C_{p1}| * BranchAdditionalTurns(C_{p1}) into each beam candidate's total.
        for (b_idx, bucket) in bucket_slices.iter().enumerate() {
            let bucket_len_usize = (bucket.end - bucket.start) as usize;
            let bucket_len_f64 = bucket_len_usize as f64;
            let min_raw = min_raw_cost_per_bucket[b_idx];
            let branch_additional_turns = if min_raw.is_finite() {
                1.0 + min_raw / bucket_len_f64
            } else {
                // Defensive fallback if a synthetic test passes an incomplete allowed_guesses slice.
                tables.bucket_turn_cost[bucket_len_usize] / bucket_len_f64
            };
            base_weighted_turns[bucket.beam_idx as usize] +=
                bucket_len_f64 * branch_additional_turns;
        }
    }

    // Step 4: Assemble final 2-step expected turns for each g1 in the beam and sort.
    let inv_c_len = 1.0 / (candidates.len() as f64);
    let mut lookahead_keys: Vec<LookaheadKey> = beam
        .into_iter()
        .enumerate()
        .map(|(beam_idx, l5_key)| {
            let expected_2step_turns = if l5_key.no_progress {
                l5_key.expected_turns
            } else {
                1.0 + base_weighted_turns[beam_idx] * inv_c_len
            };
            LookaheadKey {
                no_progress: l5_key.no_progress,
                expected_2step_turns,
                not_candidate: l5_key.not_candidate,
                l5_expected_turns: l5_key.expected_turns,
                neg_entropy: l5_key.neg_entropy,
                word_id: l5_key.word_id,
            }
        })
        .collect();

    lookahead_keys.sort_unstable();
    lookahead_keys
}

/// Selects the optimal Level 6 (2-Step Lookahead) move across `allowed_guesses`.
#[allow(clippy::too_many_arguments)]
pub fn select_move_level6(
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    constraints: &HardModeConstraints,
    config: &SolverConfig,
    parallel: bool,
) -> WordId {
    assert!(
        !candidates.is_empty(),
        "candidates cannot be empty when selecting a move"
    );
    // Short-circuit for trivial pools (|C| <= 2): Level 5 is already 2-step exact.
    if candidates.len() <= 2 {
        return select_move_level5(matrix, tables, candidates, allowed_guesses, parallel);
    }
    if allowed_guesses.is_empty() {
        return candidates[0];
    }

    let keys = evaluate_level6_beam(
        dict,
        matrix,
        tables,
        candidates,
        allowed_guesses,
        constraints,
        config,
        1,
        parallel,
    );
    keys[0].word_id
}

/// Returns the top `top_k` guesses ranked by Level 6 2-Step Lookahead Expected Turns.
#[allow(clippy::too_many_arguments)]
pub fn rank_guesses_level6(
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    candidates: &[WordId],
    allowed_guesses: &[WordId],
    constraints: &HardModeConstraints,
    config: &SolverConfig,
    top_k: usize,
    parallel: bool,
) -> Vec<ScoredGuess> {
    if candidates.is_empty() || allowed_guesses.is_empty() || top_k == 0 {
        return Vec::new();
    }
    // Short-circuit for trivial pools (|C| <= 2): Level 5 is already 2-step exact.
    if candidates.len() <= 2 {
        return rank_guesses_level5(matrix, tables, candidates, allowed_guesses, top_k, parallel);
    }

    let mut keys = evaluate_level6_beam(
        dict,
        matrix,
        tables,
        candidates,
        allowed_guesses,
        constraints,
        config,
        top_k,
        parallel,
    );

    let k = top_k.min(keys.len());
    keys.truncate(k);

    keys.into_iter()
        .map(|key| ScoredGuess {
            word_id: key.word_id,
            raw_metric: key.expected_2step_turns,
            formatted_metric: format!("{:.2} turns", key.expected_2step_turns),
            is_candidate: !key.not_candidate,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::compute_pattern;

    /// Helper building a compact sub-dictionary and its exact `PatternMatrix` from a slice of words
    /// for fast, self-contained unit tests.
    fn build_sub_env(word_strs: &[&str]) -> (Dictionary, PatternMatrix, SolverTables) {
        let full_dict = Dictionary::new();
        let mut ids: Vec<WordId> = word_strs
            .iter()
            .map(|w| {
                full_dict
                    .find_word(w)
                    .unwrap_or_else(|| panic!("word {} not in canonical dictionary", w))
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();

        let words: Vec<_> = ids.iter().map(|&id| full_dict.words[id as usize]).collect();
        let n = words.len();
        let n_f64 = n as f64;

        let mut doc_counts = [0u32; 26];
        let mut pos_counts = [[0u32; 26]; 5];
        for entry in &words {
            for i in 0..5 {
                pos_counts[i][entry.bytes[i] as usize] += 1;
            }
            let mut mask = entry.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                doc_counts[c] += 1;
                mask &= mask - 1;
            }
        }

        let mut doc_freq = [0.0f64; 26];
        for c in 0..26 {
            doc_freq[c] = (doc_counts[c] as f64) / n_f64;
        }
        let mut pos_freq = [[0.0f64; 26]; 5];
        for i in 0..5 {
            for c in 0..26 {
                pos_freq[i][c] = (pos_counts[i][c] as f64) / n_f64;
            }
        }

        let mut static_scores = Vec::with_capacity(n);
        for entry in &words {
            let mut s = 0.0;
            let mut mask = entry.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                s += doc_freq[c];
                mask &= mask - 1;
            }
            for i in 0..5 {
                s += pos_freq[i][entry.bytes[i] as usize];
            }
            static_scores.push(s);
        }

        let sub_dict = Dictionary {
            words,
            doc_freq,
            pos_freq,
            static_scores,
        };
        let matrix = PatternMatrix::new(&sub_dict);
        let tables = SolverTables::new(sub_dict.len());
        (sub_dict, matrix, tables)
    }

    #[test]
    fn test_algorithm_id_metadata_and_parsing() {
        for (idx, &alg) in AlgorithmId::ALL.iter().enumerate() {
            assert_eq!(alg.level(), (idx + 1) as u8);
            assert!(!alg.slug().is_empty());
            assert!(!alg.display_name().is_empty());
            assert!(!alg.description().is_empty());
            assert!(!alg.metric_header().is_empty());
            assert_eq!(alg.is_deterministic(), alg != AlgorithmId::Level1Random);
        }

        assert_eq!(
            AlgorithmId::parse_list("all").unwrap(),
            AlgorithmId::ALL.to_vec()
        );
        assert_eq!(
            AlgorithmId::parse_list("1,2,3,4,5,6").unwrap(),
            AlgorithmId::ALL.to_vec()
        );
        assert_eq!(
            AlgorithmId::parse_list(
                "random, static-freq, dynamic-freq, minimax, entropy, lookahead"
            )
            .unwrap(),
            AlgorithmId::ALL.to_vec()
        );
        assert_eq!(
            AlgorithmId::parse_list("5, 1, 5, entropy").unwrap(),
            vec![AlgorithmId::Level5Entropy, AlgorithmId::Level1Random]
        );

        assert!(AlgorithmId::parse_list("").is_err());
        assert!(AlgorithmId::parse_list("   ").is_err());
        assert!(AlgorithmId::parse_list("7").is_err());
        assert!(AlgorithmId::parse_list("invalid-algo").is_err());
    }

    #[test]
    fn test_solver_tables_exact_values() {
        let tables = SolverTables::new(14_855);
        assert_eq!(tables.n_log2_n.len(), 14_856);
        assert_eq!(tables.bucket_turn_cost.len(), 14_856);

        assert_eq!(tables.n_log2_n[0], 0.0);
        assert_eq!(tables.n_log2_n[1], 0.0);
        assert!((tables.n_log2_n[2] - 2.0).abs() < 1e-12);
        assert!((tables.n_log2_n[4] - 8.0).abs() < 1e-12);
        assert!((tables.n_log2_n[8] - 24.0).abs() < 1e-12);

        // Verify f(0)=0.0, f(1)=1.0, f(2)=1.5 => bucket_turn_cost = n * f(n)
        assert_eq!(tables.bucket_turn_cost[0], 0.0);
        assert!((tables.bucket_turn_cost[1] - 1.0).abs() < 1e-12);
        assert!((tables.bucket_turn_cost[2] - 3.0).abs() < 1e-12);

        // Verify n >= 3 formula: n * (1.0 + 0.43 * log2(n) + 0.015 * log2(n)^2)
        for &n in &[3usize, 4, 8, 100, 14_855] {
            let nf = n as f64;
            let l2 = nf.log2();
            let expected = nf * (1.0 + 0.43 * l2 + 0.015 * l2 * l2);
            assert!((tables.bucket_turn_cost[n] - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn test_level1_random_determinism_and_uniqueness() {
        let candidates: Vec<WordId> = (0..100).collect();
        let m1 = select_move_level1(&candidates, 42, 1, 7);
        let m2 = select_move_level1(&candidates, 42, 1, 7);
        assert_eq!(m1, m2);

        let ranked = rank_guesses_level1(&candidates, 42, 1, 7, 5);
        assert_eq!(ranked.len(), 5);
        assert_eq!(ranked[0].word_id, m1);

        for i in 0..ranked.len() {
            assert!(candidates.contains(&ranked[i].word_id));
            assert!(ranked[i].is_candidate);
            assert_eq!(ranked[i].formatted_metric, "1.00%");
            for j in (i + 1)..ranked.len() {
                assert_ne!(ranked[i].word_id, ranked[j].word_id);
            }
        }
    }

    #[test]
    fn test_level2_and_level3_consistency() {
        let dict = Dictionary::new();
        let all_candidates: Vec<WordId> = (0..dict.len() as WordId).collect();

        let best_l2 = select_move_level2(&dict, &all_candidates);
        let best_l3 = select_move_level3(&dict, &all_candidates);
        assert_eq!(best_l2, best_l3);

        let top5_l2 = rank_guesses_level2(&dict, &all_candidates, 5);
        let top5_l3 = rank_guesses_level3(&dict, &all_candidates, 5);
        assert_eq!(top5_l2.len(), 5);
        assert_eq!(top5_l3.len(), 5);
        assert_eq!(top5_l2[0].word_id, best_l2);
        assert_eq!(top5_l3[0].word_id, best_l3);

        for i in 0..5 {
            assert_eq!(top5_l2[i].word_id, top5_l3[i].word_id);
            assert!((top5_l2[i].raw_metric - top5_l3[i].raw_metric).abs() < 1e-12);
        }

        let subset_words = ["jazzy", "fuzzy", "dizzy", "fizzy", "salet"];
        let subset_ids: Vec<WordId> = subset_words
            .iter()
            .map(|w| dict.find_word(w).unwrap())
            .collect();

        let l2_sub = select_move_level2(&dict, &subset_ids);
        let l3_sub = select_move_level3(&dict, &subset_ids);
        assert_eq!(dict.get_str(l2_sub), "salet");
        assert_ne!(dict.get_str(l3_sub), "salet");
        let top_l3_sub = rank_guesses_level3(&dict, &subset_ids, 5);
        assert_eq!(top_l3_sub[0].word_id, l3_sub);
    }

    #[test]
    fn test_edge_cases_c1_c2_c3_and_consonant_trap() {
        // Build a test vocabulary containing the _IGHT consonant trap + splitting probes + common words.
        let vocab = [
            "bight", "fight", "light", "might", "night", "right", "sight", "tight", "wight",
            "blimp", "frock", "swung", "salet", "crane", "trace", "audio", "zzzzz",
        ];
        // Filter out any non-dictionary placeholder ("zzzzz").
        let valid_vocab: Vec<&str> = vocab[..16].to_vec();
        let (dict, matrix, tables) = build_sub_env(&valid_vocab);
        let all_allowed: Vec<WordId> = (0..dict.len() as WordId).collect();
        let config = SolverConfig::default();
        let constraints = HardModeConstraints::new();

        // 1. Edge case |C| == 1: Every algorithm (Levels 1..=6) must immediately pick candidates[0].
        let c1 = vec![dict.find_word("night").unwrap()];
        for alg in AlgorithmId::ALL {
            for parallel in [false, true] {
                let mv = select_move(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    &c1,
                    &all_allowed,
                    &constraints,
                    &config,
                    3,
                    0,
                    parallel,
                );
                assert_eq!(mv, c1[0], "{:?} failed |C| == 1", alg);
                let ranked = rank_guesses(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    &c1,
                    &all_allowed,
                    &constraints,
                    &config,
                    3,
                    0,
                    5,
                    parallel,
                );
                assert_eq!(ranked[0].word_id, c1[0]);
                assert!(ranked[0].is_candidate);
            }
        }

        // 2. Edge case |C| == 2: Deterministic algorithms (Levels 4, 5, 6) must pick from C
        // (preferring 50% immediate win over any splitting probe outside C!).
        let c2 = vec![
            dict.find_word("might").unwrap(),
            dict.find_word("night").unwrap(),
        ];
        for alg in [
            AlgorithmId::Level4Minimax,
            AlgorithmId::Level5Entropy,
            AlgorithmId::Level6Lookahead,
        ] {
            for parallel in [false, true] {
                let mv = select_move(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    &c2,
                    &all_allowed,
                    &constraints,
                    &config,
                    3,
                    0,
                    parallel,
                );
                assert_eq!(mv, c2[0], "{:?} failed |C| == 2 tie-break", alg);
                let ranked = rank_guesses(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    &c2,
                    &all_allowed,
                    &constraints,
                    &config,
                    3,
                    0,
                    5,
                    parallel,
                );
                assert_eq!(ranked[0].word_id, c2[0]);
                assert!(ranked[0].is_candidate);
                assert_eq!(ranked[1].word_id, c2[1]);
                assert!(ranked[1].is_candidate);
            }
        }

        // 3. Edge case |C| == 3 in the _IGHT consonant trap:
        // Candidates: ["bight", "light", "might"].
        // Guessing any of ["bight", "light", "might"] leaves the other 2 in the SAME bucket (max_bucket = 2).
        // Guessing probe "blimp" (contains b, l, m!) splits all 3 into distinct buckets of size 1 (max_bucket = 1)!
        // In Normal Mode, Levels 4, 5, 6 must choose the splitting probe ("blimp")!
        let c3 = vec![
            dict.find_word("bight").unwrap(),
            dict.find_word("light").unwrap(),
            dict.find_word("might").unwrap(),
        ];
        let blimp_id = dict.find_word("blimp").unwrap();
        for alg in [
            AlgorithmId::Level4Minimax,
            AlgorithmId::Level5Entropy,
            AlgorithmId::Level6Lookahead,
        ] {
            let mv_normal = select_move(
                alg,
                &dict,
                &matrix,
                &tables,
                &c3,
                &all_allowed,
                &constraints,
                &config,
                2,
                0,
                false,
            );
            assert_eq!(
                mv_normal,
                blimp_id,
                "{:?} should pick splitting probe 'blimp' for [bight, light, might] in Normal Mode",
                alg
            );

            // In Hard Mode (where _IGHT is locked as Green at slots 1..5), only _IGHT words are in allowed_guesses:
            let pat_ight = compute_pattern(
                &dict.words[dict.find_word("right").unwrap() as usize].bytes,
                &dict.words[c3[0] as usize].bytes,
            );
            let hard_constraints = HardModeConstraints::new().updated(
                &dict.words[dict.find_word("right").unwrap() as usize].bytes,
                pat_ight,
            );
            let hard_allowed: Vec<WordId> = all_allowed
                .iter()
                .copied()
                .filter(|&w| hard_constraints.is_satisfied_by(&dict.words[w as usize]))
                .collect();
            let hard_config = SolverConfig {
                hard_mode: true,
                ..config
            };
            let mv_hard = select_move(
                alg,
                &dict,
                &matrix,
                &tables,
                &c3,
                &hard_allowed,
                &hard_constraints,
                &hard_config,
                2,
                0,
                false,
            );
            assert!(
                hard_constraints.is_satisfied_by(&dict.words[mv_hard as usize]),
                "{:?} violated Hard Mode constraints",
                alg
            );
            assert_eq!(mv_hard, c3[0]);
        }
    }

    #[test]
    fn test_strict_progress_guard_rejects_zero_progress_probes() {
        // Candidates: ["might", "night", "right"].
        // Probe "audio" shares only 'i' at slot 3 (Yellow) with all three candidates,
        // putting all 3 candidates into the exact same non-winning bucket (max_bucket == 3 == |C|).
        // Even if `allowed_guesses` only contains `["audio", "might"]`, the Strict Progress Guard
        // must reject "audio" and pick "might"!
        let vocab = ["audio", "might", "night", "right"];
        let (dict, matrix, tables) = build_sub_env(&vocab);
        let audio_id = dict.find_word("audio").unwrap();
        let might_id = dict.find_word("might").unwrap();
        let night_id = dict.find_word("night").unwrap();
        let right_id = dict.find_word("right").unwrap();

        let candidates = vec![might_id, night_id, right_id];
        // Verify that "audio" produces the exact same pattern against all 3 candidates:
        let p_m = matrix.get(audio_id, might_id);
        let p_n = matrix.get(audio_id, night_id);
        let p_r = matrix.get(audio_id, right_id);
        assert_eq!(p_m, p_n);
        assert_eq!(p_n, p_r);

        // If allowed_guesses is ONLY [audio_id, might_id], "audio" has no_progress = true
        // and must sort strictly AFTER "might" across Levels 4, 5, and 6.
        let allowed = vec![audio_id, might_id];
        let config = SolverConfig::default();
        let constraints = HardModeConstraints::new();

        for alg in [
            AlgorithmId::Level4Minimax,
            AlgorithmId::Level5Entropy,
            AlgorithmId::Level6Lookahead,
        ] {
            let mv = select_move(
                alg,
                &dict,
                &matrix,
                &tables,
                &candidates,
                &allowed,
                &constraints,
                &config,
                1,
                0,
                false,
            );
            assert_eq!(mv, might_id, "{:?} failed Strict Progress Guard", alg);

            let ranked = rank_guesses(
                alg,
                &dict,
                &matrix,
                &tables,
                &candidates,
                &allowed,
                &constraints,
                &config,
                1,
                0,
                2,
                false,
            );
            assert_eq!(ranked[0].word_id, might_id);
        }
    }

    #[test]
    fn test_parallel_vs_sequential_determinism_and_full_game_simulations() {
        // 80-word sub-dictionary (exceeds SPARSE_CANDIDATE_THRESHOLD = 64 on Turn 1,
        // and drops below 64 on Turn 2+, testing both dense and sparse bucket accumulators!).
        let words_80 = [
            "aback", "abase", "abate", "abbey", "abbot", "abhor", "abide", "abled", "abode",
            "abort", "about", "above", "abuse", "abyss", "acorn", "acrid", "actor", "acute",
            "adage", "adapt", "adept", "admin", "admit", "adobe", "adopt", "adore", "adorn",
            "adult", "affix", "afire", "afoot", "afoul", "after", "again", "agape", "agate",
            "agent", "agile", "aging", "aglow", "agony", "agree", "ahead", "aider", "aisle",
            "alarm", "album", "alert", "algae", "alibi", "alien", "align", "alike", "alive",
            "allay", "alley", "allot", "allow", "alloy", "aloft", "alone", "along", "aloof",
            "aloud", "alpha", "altar", "alter", "amass", "amaze", "amber", "amble", "amend",
            "amiss", "amity", "among", "ample", "amply", "amuse", "angel", "anger", "angle",
            "angry", "angst", "salet", "crane", "slate", "trace", "audio", "light", "night",
        ];
        let (dict, matrix, tables) = build_sub_env(&words_80);
        assert!(dict.len() >= 80);

        let all_words: Vec<WordId> = (0..dict.len() as WordId).collect();
        let config = SolverConfig {
            beam_width: 15,
            hard_mode: false,
            seed: 42,
        };
        let constraints = HardModeConstraints::new();

        // 1. Verify that parallel = true and parallel = false produce BIT-FOR-BIT identical
        // moves and top-5 ScoredGuess lists on the root state (|C| >= 80, dense path) and a filtered state (|C| < 64, sparse path).
        let filtered_c: Vec<WordId> = all_words[..25].to_vec();
        for c_pool in [&all_words, &filtered_c] {
            for alg in AlgorithmId::ALL {
                let mv_seq = select_move(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    c_pool,
                    &all_words,
                    &constraints,
                    &config,
                    1,
                    99,
                    false,
                );
                let mv_par = select_move(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    c_pool,
                    &all_words,
                    &constraints,
                    &config,
                    1,
                    99,
                    true,
                );
                assert_eq!(mv_seq, mv_par, "{:?} parallel vs sequential mismatch", alg);

                let rank_seq = rank_guesses(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    c_pool,
                    &all_words,
                    &constraints,
                    &config,
                    1,
                    99,
                    5,
                    false,
                );
                let rank_par = rank_guesses(
                    alg,
                    &dict,
                    &matrix,
                    &tables,
                    c_pool,
                    &all_words,
                    &constraints,
                    &config,
                    1,
                    99,
                    5,
                    true,
                );
                assert_eq!(rank_seq, rank_par, "{:?} rank_guesses mismatch", alg);
                assert_eq!(rank_seq[0].word_id, mv_seq);
            }
        }

        // 2. Simulate full games from start to finish across all 6 algorithms in both Normal Mode
        // and Hard Mode for multiple target words, verifying <= 6 turns and monotonically shrinking |C|.
        let test_targets = ["abbey", "acute", "alert", "alone", "angry", "salet"];
        for hard_mode in [false, true] {
            let sim_config = SolverConfig {
                beam_width: 12,
                hard_mode,
                seed: 12345,
            };
            for &target_str in &test_targets {
                let target_id = dict.find_word(target_str).unwrap();
                for alg in AlgorithmId::ALL {
                    let mut candidates = all_words.clone();
                    let mut allowed = all_words.clone();
                    let mut hm_constraints = HardModeConstraints::new();
                    let mut solved_turn = None;

                    for turn in 1..=6 {
                        let prev_len = candidates.len();
                        let guess_id = select_move(
                            alg,
                            &dict,
                            &matrix,
                            &tables,
                            &candidates,
                            &allowed,
                            &hm_constraints,
                            &sim_config,
                            turn,
                            target_id as u64,
                            false,
                        );
                        if hard_mode {
                            assert!(
                                hm_constraints.is_satisfied_by(&dict.words[guess_id as usize]),
                                "{:?} violated Hard Mode on turn {}",
                                alg,
                                turn
                            );
                        }
                        let pat = matrix.get(guess_id, target_id);
                        if pat == WIN_PATTERN {
                            solved_turn = Some(turn);
                            break;
                        }
                        let row_g = matrix.row(guess_id);
                        candidates.retain(|&c| row_g[c as usize] == pat);
                        assert!(
                            !candidates.is_empty(),
                            "target must remain in candidates"
                        );
                        assert!(
                            candidates.len() < prev_len,
                            "{:?} failed to shrink |C| on turn {} ( stayed at {} )",
                            alg,
                            turn,
                            prev_len
                        );
                        if hard_mode {
                            hm_constraints.update(&dict.words[guess_id as usize].bytes, pat);
                            allowed
                                .retain(|&w| hm_constraints.is_satisfied_by(&dict.words[w as usize]));
                        }
                    }

                    assert!(
                        solved_turn.is_some(),
                        "{:?} (hard_mode={}) did not solve {} within 6 turns",
                        alg,
                        hard_mode,
                        target_str
                    );
                }
            }
        }
    }
}
