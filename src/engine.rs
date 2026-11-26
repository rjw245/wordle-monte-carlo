use crate::dictionary::{Dictionary, WordEntry, WordId};
use rayon::prelude::*;

/// Ternary pattern encoding (`3^5 - 1 = 242`) representing all 5 Green tiles (`🟩🟩🟩🟩🟩`).
pub const WIN_PATTERN: u8 = 242;

/// Total number of possible 5-tile ternary feedback patterns (`3^5 = 243`).
pub const NUM_PATTERNS: usize = 243;

/// Computes the exact base-3 Wordle feedback pattern (`0..=242`) for `guess` against `target`.
///
/// Both `guess` and `target` contain normalized letter indices `0..26` (`b'a' => 0`, ..., `b'z' => 25`).
///
/// Each slot `i in 0..5` receives a ternary value:
/// - `0` = Gray (Absent / excess duplicate)
/// - `1` = Yellow (Present in target at a different slot, respecting letter multiplicity)
/// - `2` = Green (Exact match at slot `i`)
///
/// Encoded as `sum_{i=0..4} tile[i] * 3^i`.
#[inline]
pub fn compute_pattern(guess: &[u8; 5], target: &[u8; 5]) -> u8 {
    let mut tiles = [0u8; 5];
    let mut unmatched = [0u8; 26];

    // Pass 1: Identify exact positional matches (Green = 2) and count unmatched target letters.
    for i in 0..5 {
        if guess[i] == target[i] {
            tiles[i] = 2;
        } else {
            unmatched[target[i] as usize] += 1;
        }
    }

    // Pass 2: Resolve misplaced letters (Yellow = 1) left-to-right against remaining unmatched counts.
    for i in 0..5 {
        if tiles[i] != 2 {
            let g = guess[i] as usize;
            if unmatched[g] > 0 {
                tiles[i] = 1;
                unmatched[g] -= 1;
            }
        }
    }

    tiles[0] + tiles[1] * 3 + tiles[2] * 9 + tiles[3] * 27 + tiles[4] * 81
}

/// Encodes 5 individual tile values (`0`, `1`, or `2`) into a base-3 pattern byte (`0..=242`).
#[inline]
pub fn encode_pattern(tiles: &[u8; 5]) -> u8 {
    debug_assert!(tiles.iter().all(|&t| t < 3), "tile value must be 0, 1, or 2");
    tiles[0] + tiles[1] * 3 + tiles[2] * 9 + tiles[3] * 27 + tiles[4] * 81
}

/// Decodes a base-3 pattern byte (`0..=242`) into its 5 per-slot tile values (`0`, `1`, or `2`).
#[inline]
pub fn decode_pattern(mut pattern: u8) -> [u8; 5] {
    debug_assert!(pattern < 243, "invalid pattern byte: {}", pattern);
    let mut tiles = [0u8; 5];
    for tile in &mut tiles {
        *tile = pattern % 3;
        pattern /= 3;
    }
    tiles
}

/// Formats a base-3 pattern byte (`0..=242`) as a 5-tile emoji string (`⬛`, `🟨`, `🟩`).
pub fn format_pattern_emoji(pattern: u8) -> String {
    let tiles = decode_pattern(pattern);
    let mut out = String::with_capacity(15);
    for &t in &tiles {
        match t {
            0 => out.push('⬛'),
            1 => out.push('🟨'),
            2 => out.push('🟩'),
            _ => unreachable!(),
        }
    }
    out
}

/// Precomputed `N x N` (`14,855 x 14,855 = 220,671,025` bytes) row-major ternary feedback matrix.
#[derive(Clone)]
pub struct PatternMatrix {
    data: Vec<u8>,
    n: usize,
}

impl PatternMatrix {
    /// Computes the complete `N x N` feedback matrix in parallel across all Rayon worker threads.
    pub fn new(dict: &Dictionary) -> Self {
        let n = dict.len();
        let mut data = vec![0u8; n * n];
        let words = &dict.words;

        data.par_chunks_mut(n)
            .enumerate()
            .for_each(|(guess_idx, row)| {
                let guess_bytes = &words[guess_idx].bytes;
                for (target_idx, cell) in row.iter_mut().enumerate() {
                    *cell = compute_pattern(guess_bytes, &words[target_idx].bytes);
                }
            });

        Self { data, n }
    }

    /// Returns the contiguous `N`-element feedback row for `guess_id` (`matrix[guess_id][0..N]`).
    #[inline(always)]
    pub fn row(&self, guess_id: WordId) -> &[u8] {
        let start = (guess_id as usize) * self.n;
        &self.data[start..start + self.n]
    }

    /// Returns the precomputed feedback pattern for `(guess_id, target_id)` in `O(1)`.
    #[inline(always)]
    pub fn get(&self, guess_id: WordId, target_id: WordId) -> u8 {
        self.data[(guess_id as usize) * self.n + (target_id as usize)]
    }

    /// Returns the dimension `N` (`14,855`) of the square matrix.
    #[inline(always)]
    pub fn n(&self) -> usize {
        self.n
    }
}

/// Cumulative official Wordle Hard Mode constraints across turns:
/// 1. Every revealed Green letter at slot `i` must remain at slot `i` in all subsequent guesses.
/// 2. Every letter's multiplicity in subsequent guesses must be at least the maximum number of
///    Green + Yellow tiles revealed for that letter in any single prior turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HardModeConstraints {
    /// Required letter index `0..26` at each slot `0..5` if revealed Green.
    pub greens: [Option<u8>; 5],
    /// Minimum required multiplicity of each letter `0..26`.
    pub min_counts: [u8; 26],
}

impl HardModeConstraints {
    /// Creates an empty (unconstrained) set of Hard Mode constraints.
    #[inline]
    pub fn new() -> Self {
        Self {
            greens: [None; 5],
            min_counts: [0u8; 26],
        }
    }

    /// Updates the constraints in-place with feedback `pattern` from guessing `guess_bytes`.
    #[inline]
    pub fn update(&mut self, guess_bytes: &[u8; 5], pattern: u8) {
        let tiles = decode_pattern(pattern);
        let mut turn_counts = [0u8; 26];

        for i in 0..5 {
            let letter = guess_bytes[i];
            match tiles[i] {
                2 => {
                    self.greens[i] = Some(letter);
                    turn_counts[letter as usize] += 1;
                }
                1 => {
                    turn_counts[letter as usize] += 1;
                }
                _ => {}
            }
        }

        for i in 0..5 {
            let c = guess_bytes[i] as usize;
            if turn_counts[c] > self.min_counts[c] {
                self.min_counts[c] = turn_counts[c];
            }
        }
    }

    /// Returns a new [`HardModeConstraints`] incorporating `(guess_bytes, pattern)`.
    #[inline]
    pub fn updated(&self, guess_bytes: &[u8; 5], pattern: u8) -> Self {
        let mut next = *self;
        next.update(guess_bytes, pattern);
        next
    }

    /// Returns `true` if `word` satisfies all accumulated Green and minimum letter count constraints.
    #[inline]
    pub fn is_satisfied_by(&self, word: &WordEntry) -> bool {
        for i in 0..5 {
            if let Some(req) = self.greens[i] {
                if word.bytes[i] != req {
                    return false;
                }
            }
        }
        for c in 0..26 {
            if word.letter_counts[c] < self.min_counts[c] {
                return false;
            }
        }
        true
    }

    /// Returns a human-readable violation message if `word` violates Hard Mode rules, or `None` if legal.
    pub fn describe_violation(&self, word: &WordEntry) -> Option<String> {
        for i in 0..5 {
            if let Some(req) = self.greens[i] {
                if word.bytes[i] != req {
                    let ch = (b'A' + req) as char;
                    return Some(format!("Hard Mode: Slot {} must be {}", i + 1, ch));
                }
            }
        }
        for c in 0..26 {
            let req_count = self.min_counts[c];
            if word.letter_counts[c] < req_count {
                let ch = (b'A' + c as u8) as char;
                if req_count == 1 {
                    return Some(format!("Hard Mode: Must contain {}", ch));
                } else {
                    return Some(format!(
                        "Hard Mode: Must contain at least {} {}'s",
                        req_count, ch
                    ));
                }
            }
        }
        None
    }
}

impl Default for HardModeConstraints {
    fn default() -> Self {
        Self::new()
    }
}

/// Fast incremental helper checking whether `word` satisfies the Hard Mode constraints
/// newly imposed by a single turn `(guess_bytes, pattern)` without scanning all 26 letters.
#[inline]
pub fn satisfies_single_turn_hard_mode(
    word: &WordEntry,
    guess_bytes: &[u8; 5],
    pattern: u8,
) -> bool {
    let tiles = decode_pattern(pattern);
    let mut turn_counts = [0u8; 26];

    for i in 0..5 {
        let letter = guess_bytes[i];
        match tiles[i] {
            2 => {
                if word.bytes[i] != letter {
                    return false;
                }
                turn_counts[letter as usize] += 1;
            }
            1 => {
                turn_counts[letter as usize] += 1;
            }
            _ => {}
        }
    }

    for i in 0..5 {
        let c = guess_bytes[i] as usize;
        if word.letter_counts[c] < turn_counts[c] {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_bytes(s: &str) -> [u8; 5] {
        assert_eq!(s.len(), 5);
        let raw = s.as_bytes();
        let mut out = [0u8; 5];
        for i in 0..5 {
            out[i] = raw[i].to_ascii_lowercase() - b'a';
        }
        out
    }

    fn entry_from_str(s: &str) -> WordEntry {
        assert_eq!(s.len(), 5);
        let raw = s.as_bytes();
        let mut ascii = [0u8; 5];
        for i in 0..5 {
            ascii[i] = raw[i].to_ascii_lowercase();
        }
        WordEntry::from_ascii(ascii)
    }

    #[test]
    fn test_pattern_encode_decode_roundtrip() {
        for p in 0..=WIN_PATTERN {
            let tiles = decode_pattern(p);
            for &t in &tiles {
                assert!(t < 3);
            }
            assert_eq!(encode_pattern(&tiles), p);
        }
        assert_eq!(decode_pattern(WIN_PATTERN), [2, 2, 2, 2, 2]);
        assert_eq!(format_pattern_emoji(WIN_PATTERN), "🟩🟩🟩🟩🟩");
        assert_eq!(format_pattern_emoji(0), "⬛⬛⬛⬛⬛");
    }

    #[test]
    fn test_duplicate_letter_wordle_rules() {
        // 1. SPEED vs ERASE:
        // Target ERASE has E at 0 and 4.
        // Guess SPEED has E at 2 and 3 -> neither is Green, both match the two E's in ERASE => Yellow, Yellow.
        // S at 0 -> Yellow (matches S at 3 in ERASE).
        // P at 1 -> Gray, D at 4 -> Gray.
        let p_speed_erase = compute_pattern(&to_bytes("speed"), &to_bytes("erase"));
        assert_eq!(decode_pattern(p_speed_erase), [1, 0, 1, 1, 0]);

        // 2. SPEED vs ABIDE:
        // Target ABIDE has only ONE E (at slot 4).
        // Guess SPEED has E at slots 2 and 3.
        // Slot 2 gets Yellow, slot 3 gets Gray!
        let p_speed_abide = compute_pattern(&to_bytes("speed"), &to_bytes("abide"));
        assert_eq!(decode_pattern(p_speed_abide), [0, 0, 1, 0, 1]);

        // 3. SPEED vs CREPE:
        // Target CREPE has E at slots 2 and 4.
        // Guess SPEED has E at slots 2 and 3.
        // Slot 2 is Green (exact match), leaving one E at slot 4 in CREPE -> slot 3 gets Yellow!
        let p_speed_crepe = compute_pattern(&to_bytes("speed"), &to_bytes("crepe"));
        assert_eq!(decode_pattern(p_speed_crepe), [0, 1, 2, 1, 0]);

        // 4. SPEED vs STEAL:
        // Target STEAL has one E at slot 2.
        // Guess SPEED has E at slots 2 and 3.
        // Pass 1 marks slot 2 Green, consuming the ONLY E in STEAL!
        // Pass 2 must mark slot 3 Gray (not Yellow!).
        let p_speed_steal = compute_pattern(&to_bytes("speed"), &to_bytes("steal"));
        assert_eq!(decode_pattern(p_speed_steal), [2, 0, 2, 0, 0]);

        // 5. ABBEY vs BABES:
        // Guess ABBEY: A(0), B(1), B(2), E(3), Y(4)
        // Target BABES: B(0), A(1), B(2), E(3), S(4)
        // Pass 1: B(2) and E(3) are Green! Unmatched in BABES: B(0), A(1), S(4).
        // Pass 2: A(0) -> Yellow, B(1) -> Yellow, Y(4) -> Gray.
        let p_abbey_babes = compute_pattern(&to_bytes("abbey"), &to_bytes("babes"));
        assert_eq!(decode_pattern(p_abbey_babes), [1, 1, 2, 2, 0]);

        // 6. GEESE vs EERIE:
        // Guess GEESE: G(0), E(1), E(2), S(3), E(4)
        // Target EERIE: E(0), E(1), R(2), I(3), E(4)
        // Pass 1: E(1) and E(4) are Green! Unmatched in EERIE: E(0), R(2), I(3) (one E left).
        // Pass 2: G(0) -> Gray, E(2) -> Yellow (consumes E(0)), S(3) -> Gray.
        let p_geese_eerie = compute_pattern(&to_bytes("geese"), &to_bytes("eerie"));
        assert_eq!(decode_pattern(p_geese_eerie), [0, 2, 1, 0, 2]);
    }

    #[test]
    fn test_hard_mode_constraints_and_violations() {
        let mut constraints = HardModeConstraints::new();
        let all_words = [
            entry_from_str("salet"),
            entry_from_str("scale"),
            entry_from_str("steal"),
            entry_from_str("eerie"),
            entry_from_str("geese"),
        ];
        for w in &all_words {
            assert!(constraints.is_satisfied_by(w));
            assert_eq!(constraints.describe_violation(w), None);
        }

        // Suppose we guess "salet" against target "scale":
        // S(0)=Green, A(1)=Yellow, L(2)=Yellow, E(3)=Yellow, T(4)=Gray
        let salet = to_bytes("salet");
        let scale = to_bytes("scale");
        let pat1 = compute_pattern(&salet, &scale);
        assert_eq!(decode_pattern(pat1), [2, 1, 1, 1, 0]);

        constraints.update(&salet, pat1);
        assert_eq!(constraints.greens[0], Some(b's' - b'a'));
        assert_eq!(constraints.min_counts[(b's' - b'a') as usize], 1);
        assert_eq!(constraints.min_counts[(b'a' - b'a') as usize], 1);
        assert_eq!(constraints.min_counts[(b'l' - b'a') as usize], 1);
        assert_eq!(constraints.min_counts[(b'e' - b'a') as usize], 1);
        assert_eq!(constraints.min_counts[(b't' - b'a') as usize], 0);

        // "scale" and "steal" both start with 's' and contain a, l, e -> valid!
        assert!(constraints.is_satisfied_by(&entry_from_str("scale")));
        assert!(constraints.is_satisfied_by(&entry_from_str("steal")));
        assert!(satisfies_single_turn_hard_mode(
            &entry_from_str("scale"),
            &salet,
            pat1
        ));

        // "alert" does not have S in slot 1:
        let alert = entry_from_str("alert");
        assert!(!constraints.is_satisfied_by(&alert));
        assert!(!satisfies_single_turn_hard_mode(&alert, &salet, pat1));
        assert_eq!(
            constraints.describe_violation(&alert),
            Some("Hard Mode: Slot 1 must be S".to_string())
        );

        // "spore" has S in slot 1 and E, but lacks A (and L):
        let spore = entry_from_str("spore");
        assert!(!constraints.is_satisfied_by(&spore));
        assert_eq!(
            constraints.describe_violation(&spore),
            Some("Hard Mode: Must contain A".to_string())
        );

        // Now test duplicate-letter multiplicity constraint:
        // Guess "geese" against "eerie" -> pattern has two Green E's and one Yellow E = 3 E's required!
        let geese = to_bytes("geese");
        let eerie = to_bytes("eerie");
        let pat_e = compute_pattern(&geese, &eerie);
        let c_e = HardModeConstraints::new().updated(&geese, pat_e);
        assert_eq!(c_e.min_counts[(b'e' - b'a') as usize], 3);
        assert!(c_e.is_satisfied_by(&entry_from_str("eerie")));
        assert!(!c_e.is_satisfied_by(&entry_from_str("steep"))); // only 2 E's, also misses E at slot 2/5
        let elide = entry_from_str("elide"); // E at 0, L at 1 (violates Green E at slot 2)
        assert_eq!(
            c_e.describe_violation(&elide),
            Some("Hard Mode: Slot 2 must be E".to_string())
        );
        // Word with E at slots 2 and 5 (indices 1 and 4) but only 2 E's total, e.g. "serve"
        let serve = entry_from_str("serve");
        assert_eq!(
            c_e.describe_violation(&serve),
            Some("Hard Mode: Must contain at least 3 E's".to_string())
        );
    }

    #[test]
    fn test_pattern_matrix_consistency() {
        let dict = Dictionary::new();
        // Build a small synthetic dictionary of 32 words for fast unit test, plus spot-check full matrix if needed,
        // or test PatternMatrix on a subset and full dictionary identity.
        let sample_words = dict.words[..64].to_vec();
        let sub_dict = Dictionary {
            words: sample_words,
            doc_freq: dict.doc_freq,
            pos_freq: dict.pos_freq,
            static_scores: dict.static_scores[..64].to_vec(),
        };
        let matrix = PatternMatrix::new(&sub_dict);
        assert_eq!(matrix.n(), 64);

        for g in 0..64u16 {
            let row = matrix.row(g);
            assert_eq!(row.len(), 64);
            assert_eq!(matrix.get(g, g), WIN_PATTERN);
            for t in 0..64u16 {
                let expected = compute_pattern(
                    &sub_dict.words[g as usize].bytes,
                    &sub_dict.words[t as usize].bytes,
                );
                assert_eq!(row[t as usize], expected);
                assert_eq!(matrix.get(g, t), expected);
                if g != t {
                    assert_ne!(expected, WIN_PATTERN);
                }
            }
        }
    }
}
