use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

/// Command-line interface for the `wordle-mc` 6-level Wordle algorithm benchmark and interactive TUI.
#[derive(Parser, Debug, Clone, PartialEq, Eq)]
#[command(
    name = "wordle-mc",
    version,
    about = "High-performance 6-level Wordle algorithm benchmark and interactive TUI"
)]
pub struct Cli {
    /// Subcommand to execute (`bench` by default when omitted).
    #[command(subcommand)]
    pub command: Option<Commands>,
}

impl Cli {
    /// Resolves the active command, defaulting to `Commands::Bench(BenchArgs::default())`
    /// when no subcommand is explicitly provided on the command line.
    #[inline]
    pub fn into_command(self) -> Commands {
        self.command
            .unwrap_or_else(|| Commands::Bench(BenchArgs::default()))
    }
}

/// Top-level subcommands supported by `wordle-mc`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum Commands {
    /// Run exhaustive or Monte Carlo benchmark across algorithms and generate reports.
    Bench(BenchArgs),
    /// Launch the interactive Ratatui Wordle game & live algorithm recommendation pager.
    #[command(visible_alias = "play")]
    Tui(TuiArgs),
}

/// CLI arguments for the `bench` subcommand.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct BenchArgs {
    /// Comma-separated levels or names (default: "1,2,3,4,5,6").
    #[arg(long, default_value = "1,2,3,4,5,6")]
    pub algorithms: String,

    /// Number of random target puzzles (omit for exhaustive 14,855).
    #[arg(long)]
    pub samples: Option<usize>,

    /// RNG seed for target sampling and Level 1 random solver (default: 42).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Enforce official Wordle Hard Mode rules (default: false).
    #[arg(long, default_value_t = false)]
    pub hard_mode: bool,

    /// Beam width K for Level 6 2-Step Lookahead (default: 30).
    #[arg(long, default_value_t = 30)]
    pub beam_width: usize,

    /// Directory for report.html, summary.csv/json, traces.csv (default: "results").
    #[arg(long, default_value = "results")]
    pub output_dir: PathBuf,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            algorithms: "1,2,3,4,5,6".to_string(),
            samples: None,
            seed: 42,
            hard_mode: false,
            beam_width: 30,
            output_dir: PathBuf::from("results"),
        }
    }
}

/// CLI arguments for the `tui` (alias `play`) subcommand.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct TuiArgs {
    /// Optional specific 5-letter secret target word.
    #[arg(long)]
    pub word: Option<String>,

    /// Optional RNG seed for secret word selection.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Start in Hard Mode (can also be toggled in-app with Ctrl+H).
    #[arg(long, default_value_t = false)]
    pub hard_mode: bool,

    /// Beam width K for Level 6 in TUI (default: 30).
    #[arg(long, default_value_t = 30)]
    pub beam_width: usize,
}

impl Default for TuiArgs {
    fn default() -> Self {
        Self {
            word: None,
            seed: None,
            hard_mode: false,
            beam_width: 30,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_default_without_subcommand() {
        let cli = Cli::try_parse_from(["wordle-mc"]).expect("parse empty args");
        assert_eq!(cli.command, None);
        let cmd = cli.into_command();
        assert_eq!(cmd, Commands::Bench(BenchArgs::default()));
    }

    #[test]
    fn test_cli_bench_subcommand_defaults_and_overrides() {
        let cli_default =
            Cli::try_parse_from(["wordle-mc", "bench"]).expect("parse bench defaults");
        assert_eq!(cli_default.into_command(), Commands::Bench(BenchArgs::default()));

        let cli_custom = Cli::try_parse_from([
            "wordle-mc",
            "bench",
            "--algorithms",
            "2,4,5,6",
            "--samples",
            "250",
            "--seed",
            "12345",
            "--hard-mode",
            "--beam-width",
            "15",
            "--output-dir",
            "custom_out",
        ])
        .expect("parse custom bench args");

        assert_eq!(
            cli_custom.into_command(),
            Commands::Bench(BenchArgs {
                algorithms: "2,4,5,6".to_string(),
                samples: Some(250),
                seed: 12345,
                hard_mode: true,
                beam_width: 15,
                output_dir: PathBuf::from("custom_out"),
            })
        );
    }

    #[test]
    fn test_cli_tui_and_play_alias() {
        let cli_tui = Cli::try_parse_from(["wordle-mc", "tui"]).expect("parse tui defaults");
        assert_eq!(cli_tui.into_command(), Commands::Tui(TuiArgs::default()));

        let cli_play = Cli::try_parse_from([
            "wordle-mc",
            "play",
            "--word",
            "salet",
            "--seed",
            "99",
            "--hard-mode",
            "--beam-width",
            "20",
        ])
        .expect("parse play alias with args");

        assert_eq!(
            cli_play.into_command(),
            Commands::Tui(TuiArgs {
                word: Some("salet".to_string()),
                seed: Some(99),
                hard_mode: true,
                beam_width: 20,
            })
        );
    }
}
