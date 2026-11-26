/// Raw compile-time embedded canonical 14,855-word NYT Wordle dictionary.
const RAW_WORDS: &str = include_str!("../data/words.txt");

/// Raw compile-time embedded canonical 2,315-word curated NYT Wordle mystery answers list.
const RAW_ANSWERS: &str = include_str!("../data/answers.txt");

/// Raw compile-time embedded English definitions (`word\tdefinition`) for the curated answers.
const RAW_DEFINITIONS: &str = include_str!("../data/definitions.tsv");

/// Compact identifier (`0..14,855`) indexing into [`Dictionary::words`].
pub type WordId = u16;

/// Precomputed metadata for a single 5-letter Wordle word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordEntry {
    /// Normalized letter indices `0..26` (`b'a' => 0`, ..., `b'z' => 25`).
    pub bytes: [u8; 5],
    /// Lowercase ASCII representation (`b'a'..=b'z'`).
    pub ascii: [u8; 5],
    /// 26-bit mask (`1 << c`) of unique letters present in this word.
    pub letter_mask: u32,
    /// Multiplicity count (`0..=5`) for each letter `0..26` in this word.
    pub letter_counts: [u8; 26],
}

impl WordEntry {
    /// Constructs a [`WordEntry`] from 5 lowercase ASCII bytes (`b'a'..=b'z'`).
    #[inline]
    pub fn from_ascii(ascii: [u8; 5]) -> Self {
        let mut bytes = [0u8; 5];
        let mut letter_mask = 0u32;
        let mut letter_counts = [0u8; 26];

        for i in 0..5 {
            let b = ascii[i];
            debug_assert!(b.is_ascii_lowercase(), "expected lowercase ASCII byte");
            let idx = b - b'a';
            bytes[i] = idx;
            letter_mask |= 1u32 << idx;
            letter_counts[idx as usize] += 1;
        }

        Self {
            bytes,
            ascii,
            letter_mask,
            letter_counts,
        }
    }

    /// Returns the 5-letter lowercase string slice for this word.
    #[inline]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.ascii).expect("WordEntry::ascii is guaranteed valid ASCII")
    }
}

/// Complete unified dictionary of valid guesses and target words, along with
/// whole-corpus static letter and positional frequency tables.
#[derive(Clone, Debug)]
pub struct Dictionary {
    /// All 14,855 words in strictly ascending lexicographical order.
    pub words: Vec<WordEntry>,
    /// Document frequency per letter `c in 0..26`: fraction of words containing `c` at least once.
    pub doc_freq: [f64; 26],
    /// Positional frequency `pos_freq[slot][c]`: fraction of words with letter `c` at `slot` (`0..5`).
    pub pos_freq: [[f64; 26]; 5],
    /// Precomputed Level 2 static frequency score for each `WordId`:
    /// `sum_{c in unique(w)} doc_freq[c] + sum_{i=0..5} pos_freq[i][w[i]]`.
    pub static_scores: Vec<f64>,
}

impl Dictionary {
    /// Parses the embedded 14,855-word dictionary and precomputes static frequencies and scores.
    pub fn new() -> Self {
        let mut words = Vec::with_capacity(14_855);
        let mut doc_counts = [0u32; 26];
        let mut pos_counts = [[0u32; 26]; 5];

        for line in RAW_WORDS.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            assert_eq!(
                trimmed.len(),
                5,
                "Dictionary word {:?} does not have length 5",
                trimmed
            );
            let raw_bytes = trimmed.as_bytes();
            let mut ascii = [0u8; 5];
            for i in 0..5 {
                let b = raw_bytes[i];
                assert!(
                    b.is_ascii_lowercase(),
                    "Dictionary word {:?} contains non-lowercase-ASCII byte",
                    trimmed
                );
                ascii[i] = b;
            }

            if let Some(prev) = words.last() {
                let prev_entry: &WordEntry = prev;
                assert!(
                    prev_entry.ascii < ascii,
                    "Dictionary words must be strictly sorted and unique: {:?} >= {:?}",
                    prev_entry.as_str(),
                    trimmed
                );
            }

            let entry = WordEntry::from_ascii(ascii);
            for i in 0..5 {
                pos_counts[i][entry.bytes[i] as usize] += 1;
            }
            let mut mask = entry.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                doc_counts[c] += 1;
                mask &= mask - 1;
            }

            words.push(entry);
        }

        assert!(
            words.len() <= (u16::MAX as usize),
            "Dictionary length {} exceeds WordId (u16) capacity",
            words.len()
        );

        let n_f64 = words.len() as f64;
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

        let mut static_scores = Vec::with_capacity(words.len());
        for entry in &words {
            let mut score = 0.0f64;
            let mut mask = entry.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                score += doc_freq[c];
                mask &= mask - 1;
            }
            for i in 0..5 {
                score += pos_freq[i][entry.bytes[i] as usize];
            }
            static_scores.push(score);
        }

        Self {
            words,
            doc_freq,
            pos_freq,
            static_scores,
        }
    }

    /// Number of words in the dictionary (`14,855`).
    #[inline]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Returns `true` if the dictionary contains no words.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Case-insensitive binary-search lookup of a 5-letter word, returning its [`WordId`].
    pub fn find_word(&self, word: &str) -> Option<WordId> {
        let trimmed = word.trim();
        if trimmed.len() != 5 {
            return None;
        }
        let raw = trimmed.as_bytes();
        let mut target_ascii = [0u8; 5];
        for i in 0..5 {
            let lower = raw[i].to_ascii_lowercase();
            if !lower.is_ascii_lowercase() {
                return None;
            }
            target_ascii[i] = lower;
        }
        self.words
            .binary_search_by_key(&target_ascii, |entry| entry.ascii)
            .ok()
            .map(|idx| idx as WordId)
    }

    /// Returns the lowercase 5-letter string slice for `id`.
    #[inline]
    pub fn get_str(&self, id: WordId) -> &str {
        self.words[id as usize].as_str()
    }

    /// Returns the sorted list of [`WordId`]s belonging to the canonical 2,315 curated
    /// NYT Wordle answer list (`data/answers.txt`) that exist in `self.words`.
    ///
    /// For small synthetic test dictionaries where no words overlap with `RAW_ANSWERS`,
    /// falls back to all `(0..self.len() as WordId).collect()`.
    pub fn curated_answer_ids(&self) -> Vec<WordId> {
        let mut ids = Vec::with_capacity(2_315);
        for line in RAW_ANSWERS.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(id) = self.find_word(trimmed) {
                ids.push(id);
            }
        }
        if ids.is_empty() {
            (0..self.len() as WordId).collect()
        } else {
            ids
        }
    }

    /// Returns `true` if `id` is in the canonical 2,315 curated NYT Wordle answer list.
    pub fn is_curated_answer_id(&self, id: WordId) -> bool {
        let pool = self.curated_answer_ids();
        pool.binary_search(&id).is_ok()
    }

    /// Samples a single mystery target [`WordId`] uniformly at random from the curated
    /// NYT Wordle answer pool (`2,315` common words).
    pub fn sample_curated_answer_id<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> WordId {
        let pool = self.curated_answer_ids();
        let idx = rng.gen_range(0..pool.len());
        pool[idx]
    }

    /// Returns the concise English dictionary definition for `id`.
    pub fn get_definition(&self, id: WordId) -> String {
        let target = self.get_str(id);
        for line in RAW_DEFINITIONS.lines() {
            if let Some((word, defn)) = line.split_once('\t') {
                if word.trim().eq_ignore_ascii_case(target) {
                    return defn.trim().to_string();
                }
            }
        }
        format!("Five-letter English word ({}).", target.to_uppercase())
    }
}

impl Default for Dictionary {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_dictionary_count_and_ordering() {
        let dict = Dictionary::new();
        assert_eq!(dict.len(), 14_855);
        assert!(!dict.is_empty());
        assert_eq!(dict.static_scores.len(), 14_855);

        for i in 0..dict.len() {
            let entry = &dict.words[i];
            assert_eq!(entry.as_str().len(), 5);
            for slot in 0..5 {
                assert!(entry.ascii[slot].is_ascii_lowercase());
                assert_eq!(entry.bytes[slot], entry.ascii[slot] - b'a');
            }
            let sum_counts: u8 = entry.letter_counts.iter().sum();
            assert_eq!(sum_counts, 5);
            let unique_letters = entry.letter_counts.iter().filter(|&&c| c > 0).count() as u32;
            assert_eq!(entry.letter_mask.count_ones(), unique_letters);

            if i > 0 {
                assert!(dict.words[i - 1].ascii < entry.ascii);
            }
        }
    }

    #[test]
    fn test_find_word_and_get_str() {
        let dict = Dictionary::new();
        for known in ["salet", "crane", "slate", "trace", "audio", "abbey", "zowie"] {
            let id = dict
                .find_word(known)
                .unwrap_or_else(|| panic!("expected {} in dictionary", known));
            assert_eq!(dict.get_str(id), known);
            assert_eq!(dict.find_word(&known.to_uppercase()), Some(id));
            assert_eq!(dict.find_word(&format!("  {} \n", known)), Some(id));
        }

        assert_eq!(dict.find_word(""), None);
        assert_eq!(dict.find_word("abcd"), None);
        assert_eq!(dict.find_word("abcdef"), None);
        assert_eq!(dict.find_word("zzzzz"), None);
        assert_eq!(dict.find_word("sal3t"), None);
    }

    #[test]
    fn test_static_frequencies_and_scores() {
        let dict = Dictionary::new();

        // For each slot 0..5, positional probabilities across a..z must sum to 1.0.
        for slot in 0..5 {
            let slot_sum: f64 = dict.pos_freq[slot].iter().sum();
            assert!(
                (slot_sum - 1.0).abs() < 1e-12,
                "slot {} pos_freq sum = {}",
                slot,
                slot_sum
            );
        }

        // Document frequencies must lie in (0.0, 1.0) and match manual check for 'e' and 'q'.
        for c in 0..26 {
            assert!(dict.doc_freq[c] > 0.0 && dict.doc_freq[c] < 1.0);
        }
        assert!(dict.doc_freq[(b'e' - b'a') as usize] > dict.doc_freq[(b'q' - b'a') as usize]);

        // Verify duplicate-letter penalty: "eerie" only gets doc_freq['e'] once in its unique-letter sum.
        let eerie_id = dict.find_word("eerie").unwrap();
        let eerie = &dict.words[eerie_id as usize];
        assert_eq!(eerie.letter_counts[(b'e' - b'a') as usize], 3);
        assert_eq!(eerie.letter_mask.count_ones(), 3); // e, r, i

        let expected_eerie_score = dict.doc_freq[(b'e' - b'a') as usize]
            + dict.doc_freq[(b'r' - b'a') as usize]
            + dict.doc_freq[(b'i' - b'a') as usize]
            + (0..5)
                .map(|slot| dict.pos_freq[slot][eerie.bytes[slot] as usize])
                .sum::<f64>();
        assert!((dict.static_scores[eerie_id as usize] - expected_eerie_score).abs() < 1e-12);
    }

    #[test]
    fn test_curated_answer_ids_and_sampling() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let dict = Dictionary::new();
        let curated = dict.curated_answer_ids();
        assert_eq!(curated.len(), 2_315);

        for i in 1..curated.len() {
            assert!(curated[i - 1] < curated[i]);
        }

        for common in ["aback", "crane", "slate", "tiger", "trace", "zonal"] {
            let id = dict.find_word(common).unwrap();
            assert!(dict.is_curated_answer_id(id), "{} should be curated", common);
        }

        for obscure in ["aahed", "qajaq", "xylyl", "zymic"] {
            let id = dict.find_word(obscure).unwrap();
            assert!(
                !dict.is_curated_answer_id(id),
                "{} should not be a curated answer",
                obscure
            );
        }

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..100 {
            let sampled_id = dict.sample_curated_answer_id(&mut rng);
            assert!(dict.is_curated_answer_id(sampled_id));
        }

        let crane_id = dict.find_word("crane").unwrap();
        let crane_def = dict.get_definition(crane_id);
        assert!(crane_def.contains("noun") || crane_def.contains("machine"));

        let aahed_id = dict.find_word("aahed").unwrap();
        let aahed_def = dict.get_definition(aahed_id);
        assert!(aahed_def.contains("AAHED"));
    }
}
