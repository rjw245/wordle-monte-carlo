pub mod cli;
pub mod dictionary;
pub mod engine;
pub mod report;
pub mod sim;
pub mod solvers;
pub mod tui;

use clap::Parser;
use cli::{BenchArgs, Cli, Commands};
use dictionary::Dictionary;
use engine::PatternMatrix;
use report::{export_all_reports, format_terminal_report, MAX_TERMINAL_WIDTH};
use sim::{run_benchmark, BenchmarkConfig};
use solvers::{AlgorithmId, SolverTables};
use std::fmt::Write as _;
use std::path::Path;

/// Formats a path string so that `prefix_len + formatted.chars().count() <= max_width`,
/// left-truncating with `"..."` when the path is long.
pub fn fit_path_within_width(path: &Path, prefix_len: usize, max_width: usize) -> String {
    let raw = path.display().to_string();
    let avail = max_width.saturating_sub(prefix_len);
    let char_count = raw.chars().count();
    if char_count <= avail {
        raw
    } else if avail <= 3 {
        ".".repeat(avail)
    } else {
        let keep = avail - 3;
        let tail: String = raw.chars().skip(char_count - keep).collect();
        format!("...{}", tail)
    }
}

/// Formats the exported artifact summary banner with every line strictly `<= 80` columns.
pub fn format_export_banner(output_dir: &Path) -> String {
    let mut out = String::with_capacity(512);
    let rule = "=".repeat(78);
    let _ = writeln!(out, "{}", rule);
    let _ = writeln!(out, "  EXPORTED BENCHMARK ARTIFACTS");

    let prefix = "  Directory   : ";
    let fitted_dir = fit_path_within_width(output_dir, prefix.len(), 78);
    let _ = writeln!(out, "{}{}", prefix, fitted_dir);

    let files = [
        ("report.html", "Interactive 5-chart Plotly HTML dashboard"),
        ("summary.csv", "Aggregate per-algorithm metrics (CSV)"),
        ("summary.json", "Aggregate per-algorithm metrics (JSON)"),
        ("traces.csv", "Complete per-puzzle game traces (CSV)"),
    ];
    for (filename, desc) in files {
        let _ = writeln!(out, "  - {:<12}: {}", filename, desc);
    }
    let _ = writeln!(out, "{}", rule);
    debug_assert!(out.lines().all(|l| l.chars().count() <= MAX_TERMINAL_WIDTH));
    out
}

/// Validates [`BenchArgs`] and returns the parsed list of [`AlgorithmId`]s.
pub fn validate_bench_args(args: &BenchArgs) -> Result<Vec<AlgorithmId>, String> {
    if args.beam_width == 0 {
        return Err("Beam width (--beam-width) must be at least 1".to_string());
    }
    if args.samples == Some(0) {
        return Err("Sample count (--samples) must be at least 1".to_string());
    }
    AlgorithmId::parse_list(&args.algorithms)
}

/// Executes a parsed [`Cli`] command against an already-initialized `(Dictionary, PatternMatrix, SolverTables)`
/// environment, returning the formatted terminal output on benchmark completion.
pub fn execute_cli_with_env(
    cli: Cli,
    dict: &Dictionary,
    matrix: &PatternMatrix,
    tables: &SolverTables,
    show_progress: bool,
) -> Result<String, String> {
    match cli.into_command() {
        Commands::Bench(args) => {
            let algorithms = validate_bench_args(&args)?;
            let bench_config = BenchmarkConfig {
                algorithms,
                samples: args.samples,
                seed: args.seed,
                hard_mode: args.hard_mode,
                beam_width: args.beam_width,
                show_progress,
            };

            let results = run_benchmark(dict, matrix, tables, &bench_config);
            export_all_reports(&results, &args.output_dir)
                .map_err(|e| format!("Failed to export reports: {}", e))?;

            let mut output = format_terminal_report(&results);
            output.push('\n');
            output.push_str(&format_export_banner(&args.output_dir));
            Ok(output)
        }
        Commands::Tui(args) => {
            tui::run_tui(dict, matrix, tables, &args).map_err(|e| e.to_string())?;
            Ok(String::new())
        }
    }
}

/// Validates and dispatches a parsed [`Cli`] command using the canonical 14,855-word dictionary.
pub fn run_with_cli(cli: Cli) -> Result<(), String> {
    let dict = Dictionary::new();

    // Fast pre-validation before constructing the 210 MB PatternMatrix.
    match cli.command.as_ref() {
        Some(Commands::Bench(args)) => {
            let _ = validate_bench_args(args)?;
        }
        Some(Commands::Tui(args)) => {
            if args.beam_width == 0 {
                return Err("Beam width (--beam-width) must be at least 1".to_string());
            }
            if let Some(ref w) = args.word {
                if dict.find_word(w).is_none() {
                    return Err(format!(
                        "Target word '{}' is not in the {}-word dictionary",
                        w.trim(),
                        dict.len()
                    ));
                }
            }
        }
        None => {}
    }

    let matrix = PatternMatrix::new(&dict);
    let tables = SolverTables::new(dict.len());

    let output = execute_cli_with_env(cli, &dict, &matrix, &tables, true)?;
    if !output.is_empty() {
        print!("{}", output);
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run_with_cli(cli) {
        eprintln!("Error: {}", err);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::TuiArgs;
    use crate::dictionary::WordEntry;
    use std::fs;
    use std::path::PathBuf;

    fn build_small_env() -> (Dictionary, PatternMatrix, SolverTables) {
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

    #[test]
    fn test_fit_path_and_export_banner_strictly_within_80_columns() {
        let short_path = Path::new("results");
        let banner_short = format_export_banner(short_path);
        assert!(banner_short.contains("report.html"));
        assert!(banner_short.contains("summary.csv"));
        assert!(banner_short.contains("summary.json"));
        assert!(banner_short.contains("traces.csv"));
        for line in banner_short.lines() {
            assert!(line.chars().count() <= MAX_TERMINAL_WIDTH);
        }

        let very_long_path = PathBuf::from(
            "/workspace/wordle-mc/target/tmp/very_long_directory_name_segment_one/segment_two/segment_three/results_output",
        );
        let banner_long = format_export_banner(&very_long_path);
        assert!(banner_long.contains("..."));
        for line in banner_long.lines() {
            assert!(
                line.chars().count() <= MAX_TERMINAL_WIDTH,
                "Line exceeded 80 chars: {:?}",
                line
            );
        }

        // Edge case when max_width - prefix_len <= 3
        let tiny = fit_path_within_width(&very_long_path, 76, 78);
        assert_eq!(tiny, "..");
    }

    #[test]
    fn test_execute_cli_with_env_bench_and_validation_errors() {
        let (dict, matrix, tables) = build_small_env();
        let out_dir = std::env::temp_dir().join("wordle_mc_main_cli_test");
        let _ = fs::remove_dir_all(&out_dir);

        let cli_ok = Cli {
            command: Some(Commands::Bench(BenchArgs {
                algorithms: "1,2,3,4,5,6".to_string(),
                samples: Some(8),
                seed: 42,
                hard_mode: true,
                beam_width: 6,
                output_dir: out_dir.clone(),
            })),
        };

        let output = execute_cli_with_env(cli_ok, &dict, &matrix, &tables, false)
            .expect("bench execution should succeed");
        assert!(output.contains("WORDLE-MC ALGORITHMIC BENCHMARK REPORT"));
        assert!(output.contains("EXPORTED BENCHMARK ARTIFACTS"));
        for line in output.lines() {
            assert!(
                line.chars().count() <= MAX_TERMINAL_WIDTH,
                "Output line exceeded 80 columns: {:?}",
                line
            );
        }
        assert!(out_dir.join("report.html").exists());
        assert!(out_dir.join("summary.csv").exists());
        assert!(out_dir.join("summary.json").exists());
        assert!(out_dir.join("traces.csv").exists());
        let _ = fs::remove_dir_all(&out_dir);

        // Validation error: beam_width == 0
        let cli_zero_beam = Cli {
            command: Some(Commands::Bench(BenchArgs {
                beam_width: 0,
                ..BenchArgs::default()
            })),
        };
        assert!(execute_cli_with_env(cli_zero_beam, &dict, &matrix, &tables, false).is_err());

        // Validation error: samples == Some(0)
        let cli_zero_samples = Cli {
            command: Some(Commands::Bench(BenchArgs {
                samples: Some(0),
                ..BenchArgs::default()
            })),
        };
        assert!(execute_cli_with_env(cli_zero_samples, &dict, &matrix, &tables, false).is_err());

        // Validation error: invalid algorithm in TUI dispatch
        let cli_bad_tui = Cli {
            command: Some(Commands::Tui(TuiArgs {
                word: Some("zzzzz".to_string()),
                seed: Some(42),
                hard_mode: false,
                beam_width: 10,
            })),
        };
        assert!(execute_cli_with_env(cli_bad_tui, &dict, &matrix, &tables, false).is_err());
    }

    #[test]
    fn test_run_with_cli_prevalidation_errors() {
        // Test fast pre-validation paths in `run_with_cli` (avoids building full 210 MB matrix)
        let bad_bench_alg = Cli {
            command: Some(Commands::Bench(BenchArgs {
                algorithms: "invalid-algo".to_string(),
                ..BenchArgs::default()
            })),
        };
        assert!(run_with_cli(bad_bench_alg).is_err());

        let bad_tui_beam = Cli {
            command: Some(Commands::Tui(TuiArgs {
                beam_width: 0,
                ..TuiArgs::default()
            })),
        };
        assert!(run_with_cli(bad_tui_beam).is_err());

        let bad_tui_word = Cli {
            command: Some(Commands::Tui(TuiArgs {
                word: Some("zzzzz".to_string()),
                ..TuiArgs::default()
            })),
        };
        assert!(run_with_cli(bad_tui_word).is_err());
    }
}
