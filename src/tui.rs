use crate::cli::TuiArgs;
use crate::dictionary::{Dictionary, WordId};
use crate::engine::{decode_pattern, HardModeConstraints, PatternMatrix, WIN_PATTERN};
use crate::sim::MAX_TURNS;
use crate::solvers::{rank_guesses, AlgorithmId, ScoredGuess, SolverConfig, SolverTables};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Table, Wrap};
use ratatui::{Frame, Terminal};
use std::io;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Number of top recommendations computed and displayed per algorithm in the TUI.
pub const TOP_K_RECOMMENDATIONS: usize = 5;

/// Official Wordle Green tile color (`#538d4e`).
pub const COLOR_GREEN: Color = Color::Rgb(83, 141, 78);
/// Official Wordle Yellow tile color (`#b59f3b`).
pub const COLOR_YELLOW: Color = Color::Rgb(181, 159, 59);
/// Official Wordle Dark Gray tile color (`#3a3a3c`).
pub const COLOR_DARK_GRAY: Color = Color::Rgb(58, 58, 60);
/// Untested keyboard key background color (`#818384`).
pub const COLOR_UNTESTED_KEY: Color = Color::Rgb(129, 131, 132);
/// Empty / active board tile background color.
pub const COLOR_EMPTY_TILE: Color = Color::Rgb(30, 41, 59);
/// Highlighted recommendation row background color.
pub const COLOR_HIGHLIGHT_ROW: Color = Color::Rgb(51, 65, 85);

/// Best-known feedback status for each of the 26 QWERTY keyboard letters (`A..=Z`),
/// ordered so `Untested < Gray < Yellow < Green`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KeyStatus {
    Untested,
    Gray,
    Yellow,
    Green,
}

impl KeyStatus {
    /// Converts a decoded ternary tile value (`0 = Gray`, `1 = Yellow`, `2 = Green`) into [`KeyStatus`].
    #[inline]
    pub const fn from_tile(tile: u8) -> Self {
        match tile {
            0 => KeyStatus::Gray,
            1 => KeyStatus::Yellow,
            2 => KeyStatus::Green,
            _ => KeyStatus::Untested,
        }
    }

    /// Returns the Ratatui [`Style`] used to render a keyboard key with this status.
    #[inline]
    pub fn style(self) -> Style {
        match self {
            KeyStatus::Green => Style::default()
                .fg(Color::White)
                .bg(COLOR_GREEN)
                .add_modifier(Modifier::BOLD),
            KeyStatus::Yellow => Style::default()
                .fg(Color::White)
                .bg(COLOR_YELLOW)
                .add_modifier(Modifier::BOLD),
            KeyStatus::Gray => Style::default().fg(Color::DarkGray).bg(COLOR_DARK_GRAY),
            KeyStatus::Untested => Style::default().fg(Color::White).bg(COLOR_UNTESTED_KEY),
        }
    }
}

/// Returns the Ratatui [`Style`] for a submitted board tile (`0 = Gray`, `1 = Yellow`, `2 = Green`).
#[inline]
fn tile_style(tile: u8) -> Style {
    match tile {
        2 => Style::default()
            .fg(Color::White)
            .bg(COLOR_GREEN)
            .add_modifier(Modifier::BOLD),
        1 => Style::default()
            .fg(Color::White)
            .bg(COLOR_YELLOW)
            .add_modifier(Modifier::BOLD),
        _ => Style::default()
            .fg(Color::White)
            .bg(COLOR_DARK_GRAY)
            .add_modifier(Modifier::BOLD),
    }
}

/// Formats the algorithm pager header `< [ Lvl k/6: Algorithm Name ] >`.
#[inline]
pub fn format_algo_pager_header(algo: AlgorithmId) -> String {
    let short_name = algo
        .display_name()
        .split_once(": ")
        .map(|(_, name)| name)
        .unwrap_or(algo.display_name());
    format!("< [ Lvl {}/6: {} ] >", algo.level(), short_name)
}

/// Interactive Wordle game state machine and lazy 6-level algorithm recommendation pager.
pub struct TuiApp<'a> {
    /// Reference to the 14,855-word unified dictionary.
    pub dict: &'a Dictionary,
    /// Reference to the precomputed `N x N` ternary pattern matrix.
    pub matrix: &'a PatternMatrix,
    /// Reference to the precomputed entropy / turn-cost lookup tables.
    pub tables: &'a SolverTables,
    /// Secret target word identifier (`0..dict.len()`).
    pub target_id: WordId,
    /// Whether official Wordle Hard Mode rules are currently enforced.
    pub hard_mode: bool,
    /// Beam width `K` for Level 6 (`2-Step Lookahead`).
    pub beam_width: usize,
    /// Base RNG seed used for random puzzle selection (`Ctrl+N`) and Level 1 sampling.
    pub seed: u64,
    /// Monotonically increasing game counter incremented on each `Ctrl+N` new puzzle.
    pub game_counter: u64,
    /// Submitted `(guess_word_id, feedback_pattern)` pairs for the current puzzle.
    pub guesses: Vec<(WordId, u8)>,
    /// Remaining candidate words `C` consistent with all submitted guesses so far.
    pub candidates: Vec<WordId>,
    /// Allowed guess pool `V_allowed` (all words in Normal Mode, or constraint-filtered in Hard Mode).
    pub allowed_guesses: Vec<WordId>,
    /// Cumulative Hard Mode constraints accumulated across `guesses`.
    pub constraints: HardModeConstraints,
    /// Remaining candidate count `|C_t|` recorded immediately before each submitted turn.
    pub candidate_history: Vec<usize>,
    /// Currently typed 0..=5 lowercase ASCII letters for the active turn.
    pub current_input: String,
    /// User-visible status, validation error, or victory/game-over banner message.
    pub status_message: String,
    /// `true` once the puzzle is either solved (`WIN_PATTERN`) or reaches `MAX_TURNS`.
    pub game_over: bool,
    /// `true` if the player solved the target word (`pattern == WIN_PATTERN`).
    pub won: bool,
    /// Currently displayed algorithm index (`0..6`, corresponding to `AlgorithmId::ALL`).
    pub selected_algo_idx: usize,
    /// Currently highlighted recommendation row (`0..5`) in the active algorithm's table.
    pub selected_rec_idx: usize,
    /// Lazily evaluated Top-5 recommendations per algorithm for the current board state.
    pub cached_recommendations: [Option<Vec<ScoredGuess>>; 6],
    /// Best revealed status (`Green > Yellow > Gray > Untested`) for each letter `a..=z`.
    pub key_statuses: [KeyStatus; 26],
}

impl<'a> TuiApp<'a> {
    /// Creates a new [`TuiApp`] initialized for a specific `target_id`.
    pub fn new(
        dict: &'a Dictionary,
        matrix: &'a PatternMatrix,
        tables: &'a SolverTables,
        target_id: WordId,
        hard_mode: bool,
        beam_width: usize,
        seed: u64,
    ) -> Self {
        assert!(!dict.is_empty(), "Dictionary cannot be empty");
        assert!(
            (target_id as usize) < dict.len(),
            "target_id {} out of range 0..{}",
            target_id,
            dict.len()
        );

        let all_words: Vec<WordId> = (0..dict.len() as WordId).collect();
        Self {
            dict,
            matrix,
            tables,
            target_id,
            hard_mode,
            beam_width: beam_width.max(1),
            seed,
            game_counter: 0,
            guesses: Vec::with_capacity(MAX_TURNS),
            candidates: all_words.clone(),
            allowed_guesses: all_words,
            constraints: HardModeConstraints::new(),
            candidate_history: Vec::with_capacity(MAX_TURNS),
            current_input: String::with_capacity(5),
            status_message: "Type a 5-letter word or press Tab/Space to auto-play.".to_string(),
            game_over: false,
            won: false,
            selected_algo_idx: 0,
            selected_rec_idx: 0,
            cached_recommendations: std::array::from_fn(|_| None),
            key_statuses: [KeyStatus::Untested; 26],
        }
    }

    /// Constructs a [`TuiApp`] from CLI [`TuiArgs`], validating `--word` and `--beam-width`.
    pub fn from_args(
        dict: &'a Dictionary,
        matrix: &'a PatternMatrix,
        tables: &'a SolverTables,
        args: &TuiArgs,
    ) -> Result<Self, String> {
        if args.beam_width == 0 {
            return Err("Beam width (--beam-width) must be at least 1".to_string());
        }

        let seed = args.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        });

        let target_id = if let Some(ref w) = args.word {
            dict.find_word(w).ok_or_else(|| {
                format!(
                    "Target word '{}' is not in the {}-word dictionary",
                    w.trim(),
                    dict.len()
                )
            })?
        } else {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            dict.sample_curated_answer_id(&mut rng)
        };

        Ok(Self::new(
            dict,
            matrix,
            tables,
            target_id,
            args.hard_mode,
            args.beam_width,
            seed,
        ))
    }

    /// Returns the currently selected [`AlgorithmId`] (`Level 1` .. `Level 6`).
    #[inline]
    pub fn selected_algorithm(&self) -> AlgorithmId {
        AlgorithmId::ALL[self.selected_algo_idx % AlgorithmId::ALL.len()]
    }

    /// Lazily computes and caches the Top-5 recommendations for `algo_idx` (`0..6`) at the
    /// current turn, returning a slice of the cached recommendations.
    pub fn ensure_recommendations(&mut self, algo_idx: usize) -> &[ScoredGuess] {
        let idx = algo_idx % AlgorithmId::ALL.len();
        if self.game_over || self.candidates.is_empty() {
            return &[];
        }

        if self.cached_recommendations[idx].is_none() {
            let algo = AlgorithmId::ALL[idx];
            let turn = self.guesses.len() + 1;
            let config = SolverConfig {
                beam_width: self.beam_width,
                hard_mode: self.hard_mode,
                seed: self.seed.wrapping_add(self.game_counter),
            };
            // Seed Level 1 TUI sampling by current candidate count and turn (never target_id).
            let puzzle_id = self.candidates.len() as u64;
            let recs = rank_guesses(
                algo,
                self.dict,
                self.matrix,
                self.tables,
                &self.candidates,
                &self.allowed_guesses,
                &self.constraints,
                &config,
                turn,
                puzzle_id,
                TOP_K_RECOMMENDATIONS,
                true,
            );
            self.cached_recommendations[idx] = Some(recs);
        }

        let recs = self.cached_recommendations[idx].as_deref().unwrap_or(&[]);
        if idx == self.selected_algo_idx {
            if recs.is_empty() {
                self.selected_rec_idx = 0;
            } else if self.selected_rec_idx >= recs.len() {
                self.selected_rec_idx = recs.len() - 1;
            }
        }
        recs
    }

    /// Lazily computes and returns the Top-5 recommendations for the currently selected algorithm.
    #[inline]
    pub fn current_recommendations(&mut self) -> &[ScoredGuess] {
        let idx = self.selected_algo_idx;
        self.ensure_recommendations(idx)
    }

    /// Starts a new random puzzle seeded deterministically from `self.seed + self.game_counter`,
    /// choosing the mystery target word exclusively from the curated NYT Wordle answer list
    /// while algorithms continue to search the entire 14,855-word dictionary.
    pub fn start_new_game(&mut self) {
        self.game_counter = self.game_counter.wrapping_add(1);
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed.wrapping_add(self.game_counter));
        self.target_id = self.dict.sample_curated_answer_id(&mut rng);

        let all_words: Vec<WordId> = (0..self.dict.len() as WordId).collect();
        self.guesses.clear();
        self.candidates = all_words.clone();
        self.allowed_guesses = all_words;
        self.constraints = HardModeConstraints::new();
        self.candidate_history.clear();
        self.current_input.clear();
        self.game_over = false;
        self.won = false;
        self.selected_rec_idx = 0;
        self.cached_recommendations = std::array::from_fn(|_| None);
        self.key_statuses = [KeyStatus::Untested; 26];
        self.status_message = "New puzzle started!".to_string();
    }

    /// Toggles `hard_mode`, recomputing `constraints` and `allowed_guesses` from `self.guesses`
    /// and invalidating `cached_recommendations`.
    pub fn toggle_hard_mode(&mut self) {
        self.hard_mode = !self.hard_mode;
        let mut constraints = HardModeConstraints::new();
        for &(guess_id, pat) in &self.guesses {
            constraints.update(&self.dict.words[guess_id as usize].bytes, pat);
        }
        self.constraints = constraints;

        if self.hard_mode {
            self.allowed_guesses = (0..self.dict.len() as WordId)
                .filter(|&w| self.constraints.is_satisfied_by(&self.dict.words[w as usize]))
                .collect();
            self.status_message = "Hard Mode enabled".to_string();
        } else {
            self.allowed_guesses = (0..self.dict.len() as WordId).collect();
            self.status_message = "Normal Mode enabled".to_string();
        }

        self.cached_recommendations = std::array::from_fn(|_| None);
        self.selected_rec_idx = 0;
    }

    /// Submits a validated `word_id` as the player's guess for the current turn.
    fn submit_guess_id(&mut self, word_id: WordId) {
        self.candidate_history.push(self.candidates.len());

        let pat = self.matrix.get(word_id, self.target_id);
        self.guesses.push((word_id, pat));

        // Upgrade QWERTY key statuses (Green > Yellow > Gray > Untested).
        let tiles = decode_pattern(pat);
        let guess_bytes = &self.dict.words[word_id as usize].bytes;
        for i in 0..5 {
            let letter_idx = guess_bytes[i] as usize;
            let tile_status = KeyStatus::from_tile(tiles[i]);
            if tile_status > self.key_statuses[letter_idx] {
                self.key_statuses[letter_idx] = tile_status;
            }
        }

        // Filter remaining candidates C.
        let row = self.matrix.row(word_id);
        self.candidates.retain(|&c| row[c as usize] == pat);

        // Update cumulative Hard Mode constraints and allowed_guesses.
        self.constraints.update(guess_bytes, pat);
        if self.hard_mode {
            self.allowed_guesses
                .retain(|&w| self.constraints.is_satisfied_by(&self.dict.words[w as usize]));
        }

        self.current_input.clear();
        self.cached_recommendations = std::array::from_fn(|_| None);
        self.selected_rec_idx = 0;

        let guess_upper = self.dict.get_str(word_id).to_uppercase();
        if pat == WIN_PATTERN {
            self.game_over = true;
            self.won = true;
            let turns = self.guesses.len();
            self.status_message = format!(
                "Solved '{}' in {} turn{}! Press Ctrl+N for a new game.",
                guess_upper,
                turns,
                if turns == 1 { "" } else { "s" }
            );
        } else if self.guesses.len() >= MAX_TURNS {
            self.game_over = true;
            self.won = false;
            let target_upper = self.dict.get_str(self.target_id).to_uppercase();
            self.status_message = format!(
                "Game over! The word was '{}'. Press Ctrl+N for a new game.",
                target_upper
            );
        } else {
            let rem = self.candidates.len();
            self.status_message = format!(
                "Turn {}: {} -> {} candidate{} left",
                self.guesses.len(),
                guess_upper,
                rem,
                if rem == 1 { "" } else { "s" }
            );
        }
    }

    /// Validates and submits `self.current_input`.
    fn submit_current_input(&mut self) {
        if self.current_input.len() < 5 {
            self.status_message = "Not enough letters".to_string();
            return;
        }

        let Some(word_id) = self.dict.find_word(&self.current_input) else {
            self.status_message =
                format!("'{}' is not in word list", self.current_input.to_uppercase());
            return;
        };

        if self.hard_mode {
            if let Some(violation_msg) = self
                .constraints
                .describe_violation(&self.dict.words[word_id as usize])
            {
                self.status_message = violation_msg;
                return;
            }
        }

        self.submit_guess_id(word_id);
    }

    /// Auto-plays (fills and immediately submits) the currently highlighted recommendation.
    fn autoplay_selected_recommendation(&mut self) {
        if self.game_over {
            return;
        }
        let sel_algo_idx = self.selected_algo_idx;
        let sel_rec_idx = self.selected_rec_idx;
        let recs = self.ensure_recommendations(sel_algo_idx);
        if recs.is_empty() {
            return;
        }
        let idx = sel_rec_idx.min(recs.len() - 1);
        let word_id = recs[idx].word_id;
        self.current_input = self.dict.get_str(word_id).to_string();
        self.submit_guess_id(word_id);
    }

    /// Processes a single terminal [`KeyEvent`]. Returns `true` if the application should exit.
    pub fn handle_key_event(&mut self, key: KeyEvent) -> bool {
        if key.kind == KeyEventKind::Release {
            return false;
        }

        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        if ctrl {
            match key.code {
                KeyCode::Char('c') | KeyCode::Char('C') => return true,
                KeyCode::Char('n') | KeyCode::Char('N') => {
                    self.start_new_game();
                    return false;
                }
                KeyCode::Char('h') | KeyCode::Char('H') => {
                    self.toggle_hard_mode();
                    return false;
                }
                _ => return false,
            }
        }

        match key.code {
            KeyCode::Esc => true,
            KeyCode::Left => {
                self.selected_algo_idx = if self.selected_algo_idx == 0 {
                    AlgorithmId::ALL.len() - 1
                } else {
                    self.selected_algo_idx - 1
                };
                if !self.game_over {
                    let _ = self.ensure_recommendations(self.selected_algo_idx);
                } else {
                    self.selected_rec_idx = 0;
                }
                false
            }
            KeyCode::Right => {
                self.selected_algo_idx = (self.selected_algo_idx + 1) % AlgorithmId::ALL.len();
                if !self.game_over {
                    let _ = self.ensure_recommendations(self.selected_algo_idx);
                } else {
                    self.selected_rec_idx = 0;
                }
                false
            }
            KeyCode::Up => {
                if !self.game_over {
                    let _ = self.ensure_recommendations(self.selected_algo_idx);
                    self.selected_rec_idx = self.selected_rec_idx.saturating_sub(1);
                }
                false
            }
            KeyCode::Down => {
                if !self.game_over {
                    let len = self.ensure_recommendations(self.selected_algo_idx).len();
                    if len > 0 && self.selected_rec_idx + 1 < len {
                        self.selected_rec_idx += 1;
                    }
                }
                false
            }
            KeyCode::Tab | KeyCode::Char(' ') if !alt => {
                self.autoplay_selected_recommendation();
                false
            }
            KeyCode::Backspace => {
                if !self.game_over {
                    self.current_input.pop();
                }
                false
            }
            KeyCode::Enter => {
                if !self.game_over {
                    self.submit_current_input();
                }
                false
            }
            KeyCode::Char(c) if !alt && c.is_ascii_alphabetic() => {
                if !self.game_over && self.current_input.len() < 5 {
                    self.current_input.push(c.to_ascii_lowercase());
                }
                false
            }
            _ => false,
        }
    }

    /// Renders the complete interactive Wordle TUI into `frame`.
    pub fn render(&mut self, frame: &mut Frame) {
        let _ = self.ensure_recommendations(self.selected_algo_idx);

        let root_chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Min(16),
                Constraint::Length(3),
            ])
            .split(frame.area());

        self.render_header(frame, root_chunks[0]);

        let body_chunks = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
            .split(root_chunks[1]);

        self.render_left_panel(frame, body_chunks[0]);
        self.render_right_panel(frame, body_chunks[1]);
        self.render_footer(frame, root_chunks[2]);
    }

    /// Renders the top status/mode header bar.
    fn render_header(&self, frame: &mut Frame, area: Rect) {
        let mode_str = if self.hard_mode { "Hard" } else { "Normal" };
        let turn_display = if self.game_over {
            format!("{}/6", self.guesses.len())
        } else {
            format!("{}/6", self.guesses.len() + 1)
        };
        let rem_c = if self.won { 0 } else { self.candidates.len() };

        let line = Line::from(vec![
            Span::styled(
                " WORDLE-MC ",
                Style::default()
                    .fg(Color::White)
                    .bg(COLOR_GREEN)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" | Mode: "),
            Span::styled(
                mode_str,
                Style::default()
                    .fg(if self.hard_mode {
                        Color::Yellow
                    } else {
                        Color::Cyan
                    })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" | Turn: {} | |C|: {} | ", turn_display, rem_c)),
            Span::styled(
                &self.status_message,
                Style::default()
                    .fg(if self.won {
                        Color::Green
                    } else {
                        Color::White
                    })
                    .add_modifier(Modifier::BOLD),
            ),
        ]);

        let header = Paragraph::new(line)
            .block(Block::default().borders(Borders::ALL).title(" Status "));
        frame.render_widget(header, area);
    }

    /// Renders the left panel containing the 5x6 Wordle grid and the colored QWERTY keyboard.
    fn render_left_panel(&self, frame: &mut Frame, area: Rect) {
        let left_chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(10), Constraint::Length(6)])
            .split(area);

        // 1. Wordle 5x6 Grid (auto-scrolling if guesses exceed 6 rows)
        let total_rows = if self.game_over {
            self.guesses.len().max(6)
        } else {
            (self.guesses.len() + 1).max(6)
        };
        let start_row = total_rows.saturating_sub(6);

        let mut board_lines = Vec::with_capacity(8);
        board_lines.push(Line::from(""));

        for r in start_row..(start_row + 6) {
            let mut spans = Vec::with_capacity(12);
            spans.push(Span::styled(
                format!(" {:>2} ", r + 1),
                Style::default().fg(Color::DarkGray),
            ));

            if r < self.guesses.len() {
                let (word_id, pat) = self.guesses[r];
                let tiles = decode_pattern(pat);
                let ascii = &self.dict.words[word_id as usize].ascii;
                for i in 0..5 {
                    let ch = (ascii[i] as char).to_ascii_uppercase();
                    spans.push(Span::styled(format!(" {} ", ch), tile_style(tiles[i])));
                    spans.push(Span::raw(" "));
                }
            } else if r == self.guesses.len() && !self.game_over {
                let typed: Vec<char> = self.current_input.chars().collect();
                for i in 0..5 {
                    let label = typed
                        .get(i)
                        .map(|c| format!("[{}]", c.to_ascii_uppercase()))
                        .unwrap_or_else(|| "[_]".to_string());
                    spans.push(Span::styled(
                        label,
                        Style::default()
                            .fg(Color::White)
                            .bg(COLOR_EMPTY_TILE)
                            .add_modifier(Modifier::BOLD),
                    ));
                    spans.push(Span::raw(" "));
                }
            } else {
                for _ in 0..5 {
                    spans.push(Span::styled(
                        " · ",
                        Style::default().fg(Color::DarkGray).bg(COLOR_EMPTY_TILE),
                    ));
                    spans.push(Span::raw(" "));
                }
            }

            board_lines.push(Line::from(spans));
        }

        let grid_widget = Paragraph::new(board_lines)
            .alignment(Alignment::Center)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Wordle Grid (5x6) "),
            );
        frame.render_widget(grid_widget, left_chunks[0]);

        // 2. QWERTY Keyboard Status
        let qwerty_rows = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"];
        let mut kb_lines = Vec::with_capacity(3);
        for row_str in qwerty_rows {
            let mut spans = Vec::with_capacity(row_str.len() * 2);
            for ch in row_str.chars() {
                let idx = (ch as u8 - b'A') as usize;
                let st = self.key_statuses[idx];
                spans.push(Span::styled(format!(" {} ", ch), st.style()));
                spans.push(Span::raw(" "));
            }
            kb_lines.push(Line::from(spans));
        }

        let kb_widget = Paragraph::new(kb_lines)
            .alignment(Alignment::Center)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" QWERTY Keyboard "),
            );
        frame.render_widget(kb_widget, left_chunks[1]);
    }

    /// Renders the right panel containing the Algorithm Pager, Top-5 Recommendations Table,
    /// Candidate Reduction History (with per-step reduction factors), and — when the final
    /// solution is shown (`self.game_over`) — a Solution Definition box that disappears when
    /// a new puzzle is started.
    fn render_right_panel(&self, frame: &mut Frame, area: Rect) {
        let right_chunks: Vec<Rect> = if self.game_over {
            Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(4),
                    Constraint::Length(6),
                    Constraint::Min(4),
                    Constraint::Length(6),
                ])
                .split(area)
                .to_vec()
        } else {
            Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(4),
                    Constraint::Length(8),
                    Constraint::Min(4),
                ])
                .split(area)
                .to_vec()
        };

        let algo = self.selected_algorithm();

        // 1. Algorithm Pager Header
        let pager_title = format_algo_pager_header(algo);
        let pager_lines = vec![
            Line::from(Span::styled(
                pager_title,
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                algo.description(),
                Style::default().fg(Color::Gray),
            )),
        ];
        let pager_widget = Paragraph::new(pager_lines)
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: true })
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Algorithm Pager (Left/Right) "),
            );
        frame.render_widget(pager_widget, right_chunks[0]);

        // 2. Top-5 Recommendations Table
        let recs = self.cached_recommendations[self.selected_algo_idx]
            .as_deref()
            .unwrap_or(&[]);

        let header = Row::new(vec![
            Cell::from("Rank"),
            Cell::from("Word"),
            Cell::from(algo.metric_header()),
            Cell::from("Role"),
        ])
        .style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        );

        let mut rows = Vec::with_capacity(TOP_K_RECOMMENDATIONS.max(1));
        if recs.is_empty() {
            rows.push(Row::new(vec![
                Cell::from("-"),
                Cell::from(if self.game_over { "DONE" } else { "NONE" }),
                Cell::from("-"),
                Cell::from("-"),
            ]));
        } else {
            for (idx, rec) in recs.iter().enumerate() {
                let is_selected = idx == self.selected_rec_idx;
                let rank_str = if is_selected {
                    format!(">#{}", idx + 1)
                } else {
                    format!(" #{}", idx + 1)
                };
                let word_up = self.dict.get_str(rec.word_id).to_uppercase();
                let role_str = if rec.is_candidate {
                    "Candidate"
                } else {
                    "Probe"
                };

                let row_style = if is_selected {
                    Style::default()
                        .fg(Color::White)
                        .bg(COLOR_HIGHLIGHT_ROW)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Gray)
                };

                rows.push(
                    Row::new(vec![
                        Cell::from(rank_str),
                        Cell::from(word_up),
                        Cell::from(rec.formatted_metric.clone()),
                        Cell::from(role_str),
                    ])
                    .style(row_style),
                );
            }
        }

        let widths = [
            Constraint::Length(5),
            Constraint::Length(7),
            Constraint::Length(14),
            Constraint::Min(10),
        ];
        let table = Table::new(rows, widths).header(header).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Top 5 Recommendations (Up/Down, Tab/Space) "),
        );
        frame.render_widget(table, right_chunks[1]);

        // 3. Candidate Reduction History (with per-step pool reduction factor)
        let mut hist_lines = Vec::new();
        if self.guesses.is_empty() {
            hist_lines.push(Line::from(format!(
                "Turn 1: {} words in initial pool",
                self.candidates.len()
            )));
        } else {
            for (idx, &(guess_id, pat)) in self.guesses.iter().enumerate() {
                let c_before = self.candidate_history.get(idx).copied().unwrap_or(0);
                let c_after = if idx + 1 < self.candidate_history.len() {
                    self.candidate_history[idx + 1]
                } else if pat == WIN_PATTERN {
                    0
                } else {
                    self.candidates.len()
                };
                let pool_after_for_factor = if idx + 1 < self.candidate_history.len() {
                    self.candidate_history[idx + 1].max(1)
                } else {
                    self.candidates.len().max(1)
                };
                let factor = (c_before as f64) / (pool_after_for_factor as f64);
                let word_up = self.dict.get_str(guess_id).to_uppercase();
                hist_lines.push(Line::from(format!(
                    "Turn {}: {} -> {} words ({:.1}x, {})",
                    idx + 1,
                    c_before,
                    c_after,
                    factor,
                    word_up
                )));
            }
        }

        let hist_widget = Paragraph::new(hist_lines)
            .wrap(Wrap { trim: true })
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Candidate Reduction History "),
            );
        frame.render_widget(hist_widget, right_chunks[2]);

        // 4. Solution Definition Box (only visible when the final solution is shown;
        // disappears automatically when the user starts a new puzzle via Ctrl+N).
        if self.game_over && right_chunks.len() >= 4 {
            let target_upper = self.dict.get_str(self.target_id).to_uppercase();
            let def_text = self.dict.get_definition(self.target_id);
            let def_lines = vec![
                Line::from(vec![
                    Span::styled(
                        format!("{}: ", target_upper),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(def_text, Style::default().fg(Color::White)),
                ]),
            ];
            let def_widget = Paragraph::new(def_lines)
                .wrap(Wrap { trim: true })
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Green))
                        .title(format!(" Word Definition ({}) ", target_upper)),
                );
            frame.render_widget(def_widget, right_chunks[3]);
        }
    }

    /// Renders the bottom keybindings footer bar.
    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let controls = "[A-Z] Type | [Enter] Submit | [Left/Right] Page Algo | [Up/Down] Select #1-#5 | [Tab/Space] Auto-Play | [Ctrl+H] Hard Mode | [Ctrl+N] New | [Esc] Quit";
        let footer = Paragraph::new(controls)
            .alignment(Alignment::Center)
            .style(Style::default().fg(Color::Gray))
            .block(Block::default().borders(Borders::ALL).title(" Controls "));
        frame.render_widget(footer, area);
    }

    /// Renders the current TUI state headlessly into a `width x height` [`TestBackend`] buffer
    /// and returns the multi-line text representation.
    pub fn render_to_buffer_string(&mut self, width: u16, height: u16) -> String {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("TestBackend terminal init");
        terminal
            .draw(|frame| self.render(frame))
            .expect("TestBackend draw");

        let buffer = terminal.backend().buffer();
        let mut out = String::with_capacity((width as usize + 1) * (height as usize));
        for y in 0..height {
            let mut line = String::with_capacity(width as usize);
            for x in 0..width {
                line.push_str(buffer[(x, y)].symbol());
            }
            out.push_str(line.trim_end());
            out.push('\n');
        }
        out
    }

    /// Alias matching the exact `render_to_Buffer_string` casing in the specification.
    #[allow(non_snake_case)]
    #[inline]
    pub fn render_to_Buffer_string(&mut self, width: u16, height: u16) -> String {
        self.render_to_buffer_string(width, height)
    }
}

/// Runs a headless TUI session over a synthetic sequence of [`KeyEvent`]s using [`TestBackend`],
/// rendering the frame before each event and returning the final rendered buffer string.
pub fn run_tui_headless<I>(
    app: &mut TuiApp<'_>,
    width: u16,
    height: u16,
    events: I,
) -> io::Result<String>
where
    I: IntoIterator<Item = KeyEvent>,
{
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend)?;

    for key in events {
        terminal.draw(|frame| app.render(frame))?;
        if app.handle_key_event(key) {
            break;
        }
    }
    terminal.draw(|frame| app.render(frame))?;

    let buffer = terminal.backend().buffer();
    let mut out = String::with_capacity((width as usize + 1) * (height as usize));
    for y in 0..height {
        let mut line = String::with_capacity(width as usize);
        for x in 0..width {
            line.push_str(buffer[(x, y)].symbol());
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    Ok(out)
}

/// RAII guard that restores terminal raw mode and alternate screen on drop or panic.
struct TerminalCleanupGuard;

impl Drop for TerminalCleanupGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Launches the interactive Ratatui Wordle terminal application.
pub fn run_tui(
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    args: &TuiArgs,
) -> io::Result<()> {
    let mut app = TuiApp::from_args(dict, matrix, tables, args)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let _guard = TerminalCleanupGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    loop {
        terminal.draw(|frame| app.render(frame))?;
        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                if app.handle_key_event(key) {
                    break;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::WordEntry;

    fn build_small_test_env() -> (Dictionary, PatternMatrix, SolverTables) {
        let words = [
            "abbey", "abide", "alert", "aloud", "audio", "babes", "baker", "bight", "crane",
            "crepe", "dight", "eager", "eerie", "elide", "erase", "fight", "geese", "gight",
            "hight", "jazzy", "light", "might", "night", "pight", "plumb", "pouch", "raise",
            "right", "salet", "scale", "serve", "sight", "slate", "speed", "spore", "steal",
            "steep", "tight", "trace", "wight", "zowie",
        ];
        let mut sorted: Vec<String> = words.iter().map(|s| s.to_ascii_lowercase()).collect();
        sorted.sort();
        sorted.dedup();

        let n = sorted.len();
        let mut entries = Vec::with_capacity(n);
        let mut doc_counts = [0u32; 26];
        let mut pos_counts = [[0u32; 26]; 5];

        for w in &sorted {
            let b = w.as_bytes();
            let e = WordEntry::from_ascii([b[0], b[1], b[2], b[3], b[4]]);
            for i in 0..5 {
                pos_counts[i][e.bytes[i] as usize] += 1;
            }
            let mut mask = e.letter_mask;
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                doc_counts[c] += 1;
                mask &= mask - 1;
            }
            entries.push(e);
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

    fn key_press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn key_ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    #[test]
    fn test_key_status_ordering_and_styles() {
        assert!(KeyStatus::Green > KeyStatus::Yellow);
        assert!(KeyStatus::Yellow > KeyStatus::Gray);
        assert!(KeyStatus::Gray > KeyStatus::Untested);
        assert_eq!(KeyStatus::from_tile(0), KeyStatus::Gray);
        assert_eq!(KeyStatus::from_tile(1), KeyStatus::Yellow);
        assert_eq!(KeyStatus::from_tile(2), KeyStatus::Green);
        assert_eq!(KeyStatus::from_tile(99), KeyStatus::Untested);

        assert_eq!(KeyStatus::Green.style().bg, Some(COLOR_GREEN));
        assert_eq!(KeyStatus::Yellow.style().bg, Some(COLOR_YELLOW));
        assert_eq!(KeyStatus::Gray.style().bg, Some(COLOR_DARK_GRAY));
        assert_eq!(KeyStatus::Untested.style().bg, Some(COLOR_UNTESTED_KEY));

        assert_eq!(tile_style(2).bg, Some(COLOR_GREEN));
        assert_eq!(tile_style(1).bg, Some(COLOR_YELLOW));
        assert_eq!(tile_style(0).bg, Some(COLOR_DARK_GRAY));
    }

    #[test]
    fn test_tui_app_from_args_and_run_tui_validation() {
        let (dict, matrix, tables) = build_small_test_env();

        // Invalid beam_width == 0
        let err_beam = TuiArgs {
            word: None,
            seed: Some(42),
            hard_mode: false,
            beam_width: 0,
        };
        assert!(TuiApp::from_args(&dict, &matrix, &tables, &err_beam).is_err());
        assert!(run_tui(&dict, &matrix, &tables, &err_beam).is_err());

        // Invalid target word not in dictionary
        let err_word = TuiArgs {
            word: Some("zzzzz".to_string()),
            seed: Some(42),
            hard_mode: false,
            beam_width: 10,
        };
        assert!(TuiApp::from_args(&dict, &matrix, &tables, &err_word).is_err());
        assert!(run_tui(&dict, &matrix, &tables, &err_word).is_err());

        // Valid specific word
        let ok_word = TuiArgs {
            word: Some("SALET".to_string()),
            seed: Some(42),
            hard_mode: true,
            beam_width: 10,
        };
        let app = TuiApp::from_args(&dict, &matrix, &tables, &ok_word).unwrap();
        assert_eq!(dict.get_str(app.target_id), "salet");
        assert!(app.hard_mode);
        assert_eq!(app.beam_width, 10);

        // Valid random word without seed
        let ok_rand = TuiArgs::default();
        let app_rand = TuiApp::from_args(&dict, &matrix, &tables, &ok_rand).unwrap();
        assert!((app_rand.target_id as usize) < dict.len());
        assert!(dict.is_curated_answer_id(app_rand.target_id));

        // Verify on full 14,855-word dictionary that random TUI targets come strictly
        // from the 2,315 curated NYT answers while candidates & allowed_guesses remain 14,855.
        let full_dict = Dictionary::new();
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        for _ in 0..50 {
            let tid = full_dict.sample_curated_answer_id(&mut rng);
            assert!(full_dict.is_curated_answer_id(tid));
        }
    }

    #[test]
    fn test_typing_validation_and_manual_submission() {
        let (dict, matrix, tables) = build_small_test_env();
        let target_id = dict.find_word("scale").unwrap();
        let mut app = TuiApp::new(&dict, &matrix, &tables, target_id, false, 10, 42);

        // Ignore key release events
        let release_event = KeyEvent::new_with_kind(
            KeyCode::Char('a'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert!(!app.handle_key_event(release_event));
        assert!(app.current_input.is_empty());

        // Type 3 letters and press Enter -> "Not enough letters"
        for ch in ['S', 'a', 'l'] {
            assert!(!app.handle_key_event(key_press(KeyCode::Char(ch))));
        }
        assert_eq!(app.current_input, "sal");
        assert!(!app.handle_key_event(key_press(KeyCode::Enter)));
        assert_eq!(app.status_message, "Not enough letters");

        // Backspace removes 'l', then type "lzz" -> "salzz" not in word list
        assert!(!app.handle_key_event(key_press(KeyCode::Backspace)));
        assert_eq!(app.current_input, "sa");
        for ch in ['l', 'z', 'z', 'x'] {
            assert!(!app.handle_key_event(key_press(KeyCode::Char(ch))));
        }
        assert_eq!(app.current_input, "salzz");
        assert!(!app.handle_key_event(key_press(KeyCode::Enter)));
        assert_eq!(app.status_message, "'SALZZ' is not in word list");

        // Replace "zz" with "et" -> "salet"
        app.handle_key_event(key_press(KeyCode::Backspace));
        app.handle_key_event(key_press(KeyCode::Backspace));
        app.handle_key_event(key_press(KeyCode::Char('e')));
        app.handle_key_event(key_press(KeyCode::Char('t')));
        assert_eq!(app.current_input, "salet");

        // Submit "salet" against "scale"
        app.handle_key_event(key_press(KeyCode::Enter));
        assert!(app.current_input.is_empty());
        assert_eq!(app.guesses.len(), 1);
        assert_eq!(app.candidate_history, vec![dict.len()]);
        assert!(!app.game_over);

        assert_eq!(app.key_statuses[(b's' - b'a') as usize], KeyStatus::Green);
        assert_eq!(app.key_statuses[(b'a' - b'a') as usize], KeyStatus::Yellow);
        assert_eq!(app.key_statuses[(b'l' - b'a') as usize], KeyStatus::Yellow);
        assert_eq!(app.key_statuses[(b'e' - b'a') as usize], KeyStatus::Yellow);
        assert_eq!(app.key_statuses[(b't' - b'a') as usize], KeyStatus::Gray);
        assert_eq!(app.key_statuses[(b'z' - b'a') as usize], KeyStatus::Untested);
    }

    #[test]
    fn test_hard_mode_toggle_and_violation_checks() {
        let (dict, matrix, tables) = build_small_test_env();
        let target_id = dict.find_word("scale").unwrap();
        let mut app = TuiApp::new(&dict, &matrix, &tables, target_id, false, 10, 42);

        for ch in "salet".chars() {
            app.handle_key_event(key_press(KeyCode::Char(ch)));
        }
        app.handle_key_event(key_press(KeyCode::Enter));
        assert_eq!(app.guesses.len(), 1);

        // Toggle Hard Mode ON with Ctrl+H
        assert!(!app.handle_key_event(key_ctrl('h')));
        assert!(app.hard_mode);
        assert_eq!(app.status_message, "Hard Mode enabled");
        assert!(app.allowed_guesses.len() < dict.len());

        // Try submitting "alert" (violates Green S in slot 1)
        for ch in "alert".chars() {
            app.handle_key_event(key_press(KeyCode::Char(ch)));
        }
        app.handle_key_event(key_press(KeyCode::Enter));
        assert_eq!(app.status_message, "Hard Mode: Slot 1 must be S");
        assert_eq!(app.guesses.len(), 1);

        // Toggle Hard Mode OFF with Ctrl+H
        assert!(!app.handle_key_event(key_ctrl('H')));
        assert!(!app.hard_mode);
        assert_eq!(app.status_message, "Normal Mode enabled");
        assert_eq!(app.allowed_guesses.len(), dict.len());
    }

    #[test]
    fn test_algorithm_pager_navigation_and_autoplay_to_win() {
        let (dict, matrix, tables) = build_small_test_env();
        let target_id = dict.find_word("tight").unwrap();
        let mut app = TuiApp::new(&dict, &matrix, &tables, target_id, false, 8, 42);

        assert_eq!(app.selected_algorithm(), AlgorithmId::Level1Random);

        // Left arrow wraps around from 0 (Level 1) to 5 (Level 6)
        app.handle_key_event(key_press(KeyCode::Left));
        assert_eq!(app.selected_algorithm(), AlgorithmId::Level6Lookahead);
        assert!(app.cached_recommendations[5].is_some());

        // Right arrow wraps around from 5 (Level 6) back to 0 (Level 1)
        app.handle_key_event(key_press(KeyCode::Right));
        assert_eq!(app.selected_algorithm(), AlgorithmId::Level1Random);

        // Page through Levels 2, 3, 4, 5
        for expected_lvl in 2..=5 {
            app.handle_key_event(key_press(KeyCode::Right));
            assert_eq!(app.selected_algorithm().level(), expected_lvl);
        }

        // Test Up/Down selection among Top-5 recommendations
        let recs_len = app.current_recommendations().len();
        assert!(recs_len >= 2);
        assert_eq!(app.selected_rec_idx, 0);
        app.handle_key_event(key_press(KeyCode::Up));
        assert_eq!(app.selected_rec_idx, 0);

        for _ in 0..10 {
            app.handle_key_event(key_press(KeyCode::Down));
        }
        assert_eq!(app.selected_rec_idx, recs_len - 1);
        app.handle_key_event(key_press(KeyCode::Up));
        assert_eq!(app.selected_rec_idx, recs_len - 2);

        // Auto-play using Tab and Space until the game is won
        app.selected_rec_idx = 0;
        let mut step = 0;
        while !app.game_over && step < MAX_TURNS {
            let key = if step % 2 == 0 {
                key_press(KeyCode::Tab)
            } else {
                key_press(KeyCode::Char(' '))
            };
            app.handle_key_event(key);
            step += 1;
        }
        assert!(app.game_over);
        assert!(app.won);
        assert!(app.status_message.contains("Solved 'TIGHT'"));
        assert!(app.current_recommendations().is_empty());

        app.handle_key_event(key_press(KeyCode::Left));
        app.handle_key_event(key_press(KeyCode::Right));
        app.handle_key_event(key_press(KeyCode::Tab));

        // Ctrl+N starts a new game
        app.handle_key_event(key_ctrl('n'));
        assert!(!app.game_over);
        assert!(!app.won);
        assert!(app.guesses.is_empty());
        assert_eq!(app.game_counter, 1);
        assert_eq!(app.status_message, "New puzzle started!");

        // Esc and Ctrl+C return true to exit
        assert!(app.handle_key_event(key_press(KeyCode::Esc)));
        assert!(app.handle_key_event(key_ctrl('c')));
    }

    #[test]
    fn test_ratatui_rendering_across_all_algorithms_and_scrolling_grid() {
        let (dict, matrix, tables) = build_small_test_env();
        let target_id = dict.find_word("tight").unwrap();
        let mut app = TuiApp::new(&dict, &matrix, &tables, target_id, false, 8, 42);

        // Type partial input "sa" and render across all 6 algorithms
        app.handle_key_event(key_press(KeyCode::Char('s')));
        app.handle_key_event(key_press(KeyCode::Char('a')));

        for lvl_idx in 0..6 {
            let screen = app.render_to_Buffer_string(110, 28);
            let algo = AlgorithmId::ALL[lvl_idx];
            assert!(screen.contains(&format_algo_pager_header(algo)));
            assert!(screen.contains(algo.metric_header()));
            assert!(screen.contains("QWERTY Keyboard"));
            assert!(screen.contains("[S] [A] [_]"));
            app.handle_key_event(key_press(KeyCode::Right));
        }

        // Clear partial input and play >6 turns to exercise automatic grid scrolling and loss state
        app.handle_key_event(key_press(KeyCode::Backspace));
        app.handle_key_event(key_press(KeyCode::Backspace));

        let wrong_id = dict.find_word("salet").unwrap();
        let events: Vec<KeyEvent> = (0..8)
            .flat_map(|_| {
                let mut v: Vec<KeyEvent> = dict
                    .get_str(wrong_id)
                    .chars()
                    .map(|c| key_press(KeyCode::Char(c)))
                    .collect();
                v.push(key_press(KeyCode::Enter));
                v
            })
            .chain(std::iter::once(key_press(KeyCode::Esc)))
            .collect();

        let scrolled_screen = run_tui_headless(&mut app, 110, 28, events).unwrap();
        assert_eq!(app.guesses.len(), 8);
        assert!(scrolled_screen.contains("Turn 8:"));
        assert!(scrolled_screen.contains("x, SALET)"));
        assert!(!scrolled_screen.contains("Word Definition ("));

        // Finish remaining turns up to MAX_TURNS and render game_over screen
        for _ in 8..MAX_TURNS {
            for ch in dict.get_str(wrong_id).chars() {
                app.handle_key_event(key_press(KeyCode::Char(ch)));
            }
            app.handle_key_event(key_press(KeyCode::Enter));
        }
        assert!(app.game_over);
        assert!(!app.won);
        let final_screen = app.render_to_buffer_string(110, 28);
        assert!(final_screen.contains("DONE"));
        assert!(final_screen.contains("Game over!"));
        assert!(final_screen.contains("Word Definition (TIGHT)"));

        // Starting a new game via Ctrl+N hides the Word Definition box
        app.handle_key_event(key_ctrl('n'));
        let new_game_screen = app.render_to_buffer_string(110, 28);
        assert!(!new_game_screen.contains("Word Definition ("));
    }
}
