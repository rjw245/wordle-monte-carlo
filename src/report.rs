use crate::dictionary::Dictionary;
use crate::engine::{compute_pattern, format_pattern_emoji};
use crate::sim::{AlgorithmMetrics, BenchmarkResults, PuzzleTrace, MAX_TURNS};
use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

/// Maximum allowed terminal line width in characters (`80` columns).
pub const MAX_TERMINAL_WIDTH: usize = 80;

/// Formats a `mean_guesses` value in exactly 5 characters.
#[inline]
fn fmt_mean_5(v: f64) -> String {
    if v < 10.0 {
        format!("{:>5.3}", v)
    } else {
        format!("{:>5.2}", v)
    }
}

/// Formats a `std_dev_guesses` value in exactly 4 characters.
#[inline]
fn fmt_sd_4(v: f64) -> String {
    if v < 10.0 {
        format!("{:>4.2}", v)
    } else {
        format!("{:>4.1}", v)
    }
}

/// Formats a percentile (`Med` or `P99`) in exactly 3 characters.
#[inline]
fn fmt_pct_3(v: f64) -> String {
    if v < 10.0 {
        format!("{:>3.1}", v)
    } else {
        format!("{:>3.0}", v)
    }
}

/// Formats `max_guesses` in exactly 3 characters (`"20+"` if any puzzle went unsolved).
#[inline]
fn fmt_max_3(m: &AlgorithmMetrics) -> String {
    if m.unsolved_at_20 > 0 {
        "20+".to_string()
    } else {
        format!("{:>3}", m.max_guesses)
    }
}

/// Formats wall-clock time in seconds in exactly 6 characters.
#[inline]
fn fmt_time_s_6(total_time_ms: f64) -> String {
    let secs = total_time_ms / 1000.0;
    if secs < 100.0 {
        format!("{:>6.2}", secs)
    } else if secs < 1000.0 {
        format!("{:>6.1}", secs)
    } else {
        format!("{:>6.0}", secs)
    }
}

/// Formats a population-mean candidate count `|C_t|` in `width` characters.
#[inline]
fn fmt_cand_col(v: f64, width: usize) -> String {
    if v >= 999.5 {
        format!("{:>width$.0}", v, width = width)
    } else if v >= 10.0 {
        format!("{:>width$.1}", v, width = width)
    } else {
        format!("{:>width$.2}", v, width = width)
    }
}

/// Formats the complete terminal benchmark report with every line strictly `<= 80` characters wide.
///
/// Includes:
/// 1. Run configuration header banner (`Normal` vs `Hard` mode, puzzle count, beam width, seed).
/// 2. Aggregate Performance Table (`Algorithm | Win<=6 | Mean | SD | Med | P99 | Max | Time(s)`).
/// 3. Compact ASCII Guess Distribution Histograms (`Turns 1..6, 7+`) per algorithm.
/// 4. Candidate Pool Reduction Summary (`E[|C_t|]` across Turns `T1..T6`).
pub fn format_terminal_report(results: &BenchmarkResults) -> String {
    let mut out = String::with_capacity(4096);
    let rule_eq = "=".repeat(78);
    let rule_dash = "-".repeat(78);
    let mode_label = if results.hard_mode { "Hard" } else { "Normal" };

    // 1. Header Banner (78 columns)
    let _ = writeln!(out, "{}", rule_eq);
    let _ = writeln!(
        out,
        "  WORDLE-MC ALGORITHMIC BENCHMARK REPORT (6-LEVEL HIERARCHY)"
    );
    let _ = writeln!(
        out,
        "  Mode: {:<6} | Puzzles: {:>6} | Beam K: {:>3} | Seed: {:>10}",
        mode_label, results.num_targets, results.beam_width, results.seed
    );
    let _ = writeln!(out, "{}", rule_eq);
    let _ = writeln!(out);

    // 2. Aggregate Performance Table (78 columns)
    let _ = writeln!(out, "  1. AGGREGATE PERFORMANCE SUMMARY");
    let _ = writeln!(out, "{}", rule_dash);
    let _ = writeln!(
        out,
        "{:<27} | {:>6} | {:>5} | {:>4} | {:>3} | {:>3} | {:>3} | {:>6}",
        "Algorithm", "Win<=6", "Mean", "SD", "Med", "P99", "Max", "Time/s"
    );
    let _ = writeln!(out, "{}", rule_dash);

    for m in &results.metrics {
        let win_str = if m.win_rate_6 >= 99.995 {
            "100.0%".to_string()
        } else {
            format!("{:>5.1}%", m.win_rate_6)
        };
        let _ = writeln!(
            out,
            "{:<27} | {:>6} | {} | {} | {} | {} | {} | {}",
            m.algorithm_name,
            win_str,
            fmt_mean_5(m.mean_guesses),
            fmt_sd_4(m.std_dev_guesses),
            fmt_pct_3(m.median_guesses),
            fmt_pct_3(m.p99_guesses),
            fmt_max_3(m),
            fmt_time_s_6(m.total_time_ms),
        );
    }
    let _ = writeln!(out, "{}", rule_dash);
    let _ = writeln!(out);

    // 3. Compact ASCII Guess Distribution Histograms (<= 66 columns)
    let _ = writeln!(out, "  2. GUESS COUNT DISTRIBUTION HISTOGRAMS (1..6, 7+)");
    let _ = writeln!(out, "{}", rule_dash);

    let bar_max_width: usize = 34;
    for (idx, m) in results.metrics.iter().enumerate() {
        if idx > 0 {
            let _ = writeln!(out);
        }
        let _ = writeln!(
            out,
            "  [{}] (Win<=6: {:.2}%, Mean: {:.3}, Unsolved: {})",
            m.algorithm_name, m.win_rate_6, m.mean_guesses, m.unsolved_at_20
        );

        let g7_plus: u32 = m.guess_histogram[7..=20].iter().sum::<u32>() + m.guess_histogram[0];
        let buckets: [(&str, u32); 7] = [
            ("1 ", m.guess_histogram[1]),
            ("2 ", m.guess_histogram[2]),
            ("3 ", m.guess_histogram[3]),
            ("4 ", m.guess_histogram[4]),
            ("5 ", m.guess_histogram[5]),
            ("6 ", m.guess_histogram[6]),
            ("7+", g7_plus),
        ];

        let max_bucket_count = buckets
            .iter()
            .map(|&(_, c)| c)
            .max()
            .unwrap_or(1)
            .max(1);
        let denom = (m.num_puzzles.max(1)) as f64;

        for (label, count) in buckets {
            let pct = (count as f64) * 100.0 / denom;
            let filled = if count == 0 {
                0
            } else {
                (((count as f64) / (max_bucket_count as f64)) * (bar_max_width as f64))
                    .round()
                    .clamp(1.0, bar_max_width as f64) as usize
            };
            let empty = bar_max_width - filled;
            let bar: String =
                std::iter::repeat('█')
                    .take(filled)
                    .chain(std::iter::repeat('·').take(empty))
                    .collect();
            let _ = writeln!(
                out,
                "    {} | {} ({:>5} | {:>5.1}%)",
                label, bar, count, pct
            );
        }
    }
    let _ = writeln!(out, "{}", rule_dash);
    let _ = writeln!(out);

    // 4. Candidate Pool Reduction Summary (76 columns)
    let _ = writeln!(
        out,
        "  3. POPULATION MEAN REMAINING CANDIDATES E[|C_t|] (TURNS 1..6)"
    );
    let _ = writeln!(out, "{}", rule_dash);
    let _ = writeln!(
        out,
        "{:<27} | {:>5} | {:>6} | {:>5} | {:>5} | {:>5} | {:>5}",
        "Algorithm", "T1", "T2", "T3", "T4", "T5", "T6"
    );
    let _ = writeln!(out, "{}", rule_dash);
    for m in &results.metrics {
        let c = &m.mean_candidates_by_turn;
        let _ = writeln!(
            out,
            "{:<27} | {} | {} | {} | {} | {} | {}",
            m.algorithm_name,
            fmt_cand_col(c[0], 5),
            fmt_cand_col(c[1], 6),
            fmt_cand_col(c[2], 5),
            fmt_cand_col(c[3], 5),
            fmt_cand_col(c[4], 5),
            fmt_cand_col(c[5], 5),
        );
    }
    let _ = writeln!(out, "{}", rule_dash);

    out
}

/// Formats a single [`PuzzleTrace`] as a vertical turn-by-turn table where every line
/// is strictly `<= 80` characters wide.
pub fn format_puzzle_trace(dict: &Dictionary, trace: &PuzzleTrace) -> String {
    let mut out = String::with_capacity(512);
    let border = "-".repeat(64);
    let status = if trace.solved {
        format!(
            "Solved in {} turn{} (Won<=6: {})",
            trace.turns,
            if trace.turns == 1 { "" } else { "s" },
            if trace.won_in_6 { "Yes" } else { "No" }
        )
    } else {
        format!("Unsolved after {} turns", trace.turns)
    };

    let _ = writeln!(out, "{}", border);
    let _ = writeln!(
        out,
        "  Target: {} | {}",
        trace.target_word.to_uppercase(),
        trace.algorithm.display_name()
    );
    let _ = writeln!(out, "  Result: {}", status);
    let _ = writeln!(out, "{}", border);
    let _ = writeln!(
        out,
        "  Turn | Guess | Feedback   | Role  | Remaining |C|"
    );
    let _ = writeln!(
        out,
        "-------+-------+------------+-------+----------------"
    );

    let num_steps = trace
        .guesses
        .len()
        .min(trace.patterns.len())
        .min(trace.candidates_before_turn.len());

    for idx in 0..num_steps {
        let guess_id = trace.guesses[idx];
        let pat = trace.patterns[idx];
        let c_before = trace.candidates_before_turn[idx];
        let guess_bytes = &dict.words[guess_id as usize].bytes;

        // A guess on turn `idx` belonged to the remaining candidate pool `C` before turn `idx`
        // if and only if it is consistent with all prior turns `0..idx`.
        let is_cand = (0..idx).all(|prev| {
            let prev_gid = trace.guesses[prev];
            let prev_pat = trace.patterns[prev];
            compute_pattern(&dict.words[prev_gid as usize].bytes, guess_bytes) == prev_pat
        });

        let role = if is_cand { "Cand " } else { "Probe" };
        let emoji = format_pattern_emoji(pat);
        let word_up = dict.get_str(guess_id).to_uppercase();

        let _ = writeln!(
            out,
            "  {:>4} | {} | {} | {} | {:>13}",
            idx + 1,
            word_up,
            emoji,
            role,
            c_before
        );
    }

    let _ = writeln!(out, "{}", border);
    out
}

/// Writes per-algorithm aggregate metrics to a CSV file (`summary.csv`).
pub fn write_summary_csv(results: &BenchmarkResults, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = fs::File::create(path)?;
    writeln!(
        file,
        "level,algorithm_slug,algorithm_name,num_puzzles,wins_in_6,win_rate_6,unsolved_at_20,mean_guesses,std_dev_guesses,median_guesses,p90_guesses,p99_guesses,max_guesses,total_time_ms,amortized_us_per_puzzle,g1,g2,g3,g4,g5,g6,g7_plus,c_turn1,c_turn2,c_turn3,c_turn4,c_turn5,c_turn6"
    )?;

    for m in &results.metrics {
        let g7_plus: u32 = m.guess_histogram[7..=20].iter().sum::<u32>() + m.guess_histogram[0];
        let c = &m.mean_candidates_by_turn;
        writeln!(
            file,
            "{},{},\"{}\",{},{},{:.6},{},{:.6},{:.6},{:.4},{:.4},{:.4},{},{:.4},{:.4},{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            m.level,
            m.algorithm.slug(),
            m.algorithm_name,
            m.num_puzzles,
            m.wins_in_6,
            m.win_rate_6,
            m.unsolved_at_20,
            m.mean_guesses,
            m.std_dev_guesses,
            m.median_guesses,
            m.p90_guesses,
            m.p99_guesses,
            m.max_guesses,
            m.total_time_ms,
            m.amortized_us_per_puzzle,
            m.guess_histogram[1],
            m.guess_histogram[2],
            m.guess_histogram[3],
            m.guess_histogram[4],
            m.guess_histogram[5],
            m.guess_histogram[6],
            g7_plus,
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
        )?;
    }

    Ok(())
}

#[derive(Serialize)]
struct SummaryJsonExport<'a> {
    hard_mode: bool,
    beam_width: usize,
    seed: u64,
    num_targets: usize,
    metrics: &'a [AlgorithmMetrics],
}

/// Writes benchmark metadata and per-algorithm aggregate metrics to a JSON file (`summary.json`).
pub fn write_summary_json(results: &BenchmarkResults, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let payload = SummaryJsonExport {
        hard_mode: results.hard_mode,
        beam_width: results.beam_width,
        seed: results.seed,
        num_targets: results.num_targets,
        metrics: &results.metrics,
    };
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(path, json)
}

/// Writes per-puzzle simulation traces across all evaluated algorithms to a CSV file (`traces.csv`).
pub fn write_traces_csv(results: &BenchmarkResults, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::with_capacity(results.num_targets * results.metrics.len() * 48 + 128);
    out.push_str(
        "target_id,target,algorithm_level,algorithm,turns,won_in_6,solved,guesses,candidates_before_turn\n",
    );

    for traces in &results.traces_by_algorithm {
        for tr in traces {
            let guesses_joined = tr.guess_words.join("->");
            let cands_joined: String = tr
                .candidates_before_turn
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join("->");
            let _ = writeln!(
                out,
                "{},{},{},{},{},{},{},{},{}",
                tr.target_id,
                tr.target_word,
                tr.algorithm.level(),
                tr.algorithm.slug(),
                tr.turns,
                tr.won_in_6,
                tr.solved,
                guesses_joined,
                cands_joined
            );
        }
    }

    fs::write(path, out)
}

/// Precomputed chart series embedded into the standalone Plotly HTML dashboard (`report.html`).
#[derive(Serialize)]
struct HtmlDashboardData<'a> {
    hard_mode: bool,
    beam_width: usize,
    seed: u64,
    num_targets: usize,
    metrics: &'a [AlgorithmMetrics],
    /// Chart 2: Cumulative win rate `%` for turns `1..=12` per algorithm.
    cumulative_win_pct: Vec<Vec<f64>>,
    /// Chart 3: Clamped `max(E[|C_t|], 0.001)` for turns `1..=10` per algorithm.
    candidate_reduction_curve: Vec<Vec<f64>>,
    /// Chart 5: Top hardest target word labels (uppercase).
    hardest_words: Vec<String>,
    /// Chart 5: Heatmap Z matrix `[alg_idx][word_idx]` of turns taken.
    hardest_turns_z: Vec<Vec<u8>>,
    /// Chart 5: Heatmap hover tooltips `[alg_idx][word_idx]` showing exact guess paths.
    hardest_hover_text: Vec<Vec<String>>,
}

/// Builds the [`HtmlDashboardData`] structure including the Top-25 hardest words heatmap.
fn build_html_dashboard_data(results: &BenchmarkResults) -> HtmlDashboardData<'_> {
    let num_algs = results.metrics.len();
    let mut cumulative_win_pct = Vec::with_capacity(num_algs);
    let mut candidate_reduction_curve = Vec::with_capacity(num_algs);

    for m in &results.metrics {
        let denom = (m.num_puzzles.max(1)) as f64;
        let mut cum = 0u32;
        let mut curve_12 = Vec::with_capacity(12);
        for t in 1..=12 {
            cum += m.guess_histogram[t];
            curve_12.push((cum as f64) * 100.0 / denom);
        }
        cumulative_win_pct.push(curve_12);

        let c_curve: Vec<f64> = m.mean_candidates_by_turn[..10]
            .iter()
            .map(|&v| v.max(0.001))
            .collect();
        candidate_reduction_curve.push(c_curve);
    }

    // Select top min(25, num_targets) hardest target words by mean turns across evaluated algorithms.
    let top_n = results.num_targets.min(25);
    let mut word_difficulty: Vec<(usize, u64, u8)> = Vec::with_capacity(results.num_targets);

    if num_algs > 0 {
        for t_idx in 0..results.num_targets {
            let mut sum_turns = 0u64;
            let mut max_turn = 0u8;
            for alg_idx in 0..num_algs {
                if let Some(tr) = results.traces_by_algorithm[alg_idx].get(t_idx) {
                    let effective_t = if tr.solved {
                        tr.turns
                    } else {
                        (MAX_TURNS as u8) + 1
                    };
                    sum_turns += effective_t as u64;
                    if effective_t > max_turn {
                        max_turn = effective_t;
                    }
                }
            }
            word_difficulty.push((t_idx, sum_turns, max_turn));
        }
    }

    // Sort descending by (sum_turns, max_turn), breaking ties by ascending target_idx.
    word_difficulty.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    word_difficulty.truncate(top_n);

    let mut hardest_words = Vec::with_capacity(top_n);
    for &(t_idx, _, _) in &word_difficulty {
        let word_label = results
            .traces_by_algorithm
            .first()
            .and_then(|v| v.get(t_idx))
            .map(|tr| tr.target_word.to_uppercase())
            .unwrap_or_else(|| format!("#{}", results.target_ids[t_idx]));
        hardest_words.push(word_label);
    }

    let mut hardest_turns_z = Vec::with_capacity(num_algs);
    let mut hardest_hover_text = Vec::with_capacity(num_algs);

    for alg_idx in 0..num_algs {
        let mut z_row = Vec::with_capacity(top_n);
        let mut hover_row = Vec::with_capacity(top_n);
        let alg_name = &results.metrics[alg_idx].algorithm_name;

        for &(t_idx, _, _) in &word_difficulty {
            if let Some(tr) = results.traces_by_algorithm[alg_idx].get(t_idx) {
                z_row.push(tr.turns);
                let path_up: Vec<String> =
                    tr.guess_words.iter().map(|w| w.to_uppercase()).collect();
                let status_str = if tr.solved {
                    format!("{} turns", tr.turns)
                } else {
                    format!("{}+ (Unsolved)", tr.turns)
                };
                hover_row.push(format!(
                    "<b>Target: {}</b><br>{}<br>Result: {}<br>Path: {}",
                    tr.target_word.to_uppercase(),
                    alg_name,
                    status_str,
                    path_up.join(" -> ")
                ));
            }
        }
        hardest_turns_z.push(z_row);
        hardest_hover_text.push(hover_row);
    }

    HtmlDashboardData {
        hard_mode: results.hard_mode,
        beam_width: results.beam_width,
        seed: results.seed,
        num_targets: results.num_targets,
        metrics: &results.metrics,
        cumulative_win_pct,
        candidate_reduction_curve,
        hardest_words,
        hardest_turns_z,
        hardest_hover_text,
    }
}

/// Generates the standalone interactive HTML report (`report.html`) powered by Plotly.js
/// containing all 5 visual analytics charts and embedded simulation JSON.
pub fn write_html_report(results: &BenchmarkResults, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let dashboard = build_html_dashboard_data(results);
    let embedded_json = serde_json::to_string(&dashboard)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mode_str = if results.hard_mode {
        "Hard Mode"
    } else {
        "Normal Mode"
    };

    let mut table_rows = String::new();
    for m in &results.metrics {
        let _ = writeln!(
            table_rows,
            "<tr><td>{}</td><td><b>{}</b></td><td>{:.2}%</td><td>{:.3}</td><td>{:.3}</td><td>{:.1}</td><td>{:.1}</td><td>{}</td><td>{:.1} ms</td><td>{:.1} &micro;s</td></tr>",
            m.level,
            m.algorithm_name,
            m.win_rate_6,
            m.mean_guesses,
            m.std_dev_guesses,
            m.median_guesses,
            m.p99_guesses,
            fmt_max_3(m).trim(),
            m.total_time_ms,
            m.amortized_us_per_puzzle
        );
    }

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wordle-MC Algorithmic Benchmark Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --green: #538d4e;
      --yellow: #b59f3b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    header {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 24px;
    }}
    header h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
    header p {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 24px;
    }}
    .card h2 {{ margin: 0 0 12px 0; font-size: 18px; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(580px, 1fr));
      gap: 24px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }}
    th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .chart-box {{ width: 100%; height: 420px; }}
    .chart-box-tall {{ width: 100%; height: 480px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Wordle-MC Algorithmic Benchmark Dashboard</h1>
      <p>Mode: <b>{mode_str}</b> &bull; Evaluated Target Puzzles: <b>{num_targets}</b> &bull; Level 6 Beam Width K: <b>{beam_width}</b> &bull; RNG Seed: <b>{seed}</b></p>
    </header>

    <div class="card">
      <h2>Aggregate Statistical Summary (Levels 1 &rarr; 6)</h2>
      <table>
        <thead>
          <tr>
            <th>Lvl</th>
            <th>Algorithm</th>
            <th>Win Rate (&le;6)</th>
            <th>Mean Turns</th>
            <th>Std Dev</th>
            <th>Median</th>
            <th>P99</th>
            <th>Max</th>
            <th>Total Time</th>
            <th>Amortized / Puzzle</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>1. Guess Count Distribution (1..6, 7+)</h2>
        <div id="chart-guess-dist" class="chart-box"></div>
      </div>
      <div class="card">
        <h2>2. Cumulative Win-Rate / Survival Curve (Turns 1..12)</h2>
        <div id="chart-survival" class="chart-box"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>3. Candidate Pool Reduction Curve E[|C_t|] (Log Scale)</h2>
        <div id="chart-candidates" class="chart-box"></div>
      </div>
      <div class="card">
        <h2>4. Speed vs. Accuracy Pareto Frontier</h2>
        <div id="chart-pareto" class="chart-box"></div>
      </div>
    </div>

    <div class="card">
      <h2>5. Hardest Target Words / Tail Comparison Heatmap</h2>
      <div id="chart-heatmap" class="chart-box-tall"></div>
    </div>
  </div>

  <script>
    const DATA = {embedded_json};
    const PALETTE = ['#94a3b8', '#38bdf8', '#818cf8', '#f59e0b', '#10b981', '#ec4899'];
    const baseLayout = {{
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {{ color: '#f8fafc' }},
      margin: {{ t: 24, r: 24, b: 56, l: 60 }},
      legend: {{ orientation: 'h', y: -0.2 }}
    }};

    // Chart 1: Guess Count Distribution (Grouped Bar Chart)
    const distBuckets = ['1', '2', '3', '4', '5', '6', '7+'];
    const distTraces = DATA.metrics.map((m, idx) => {{
      const denom = Math.max(m.num_puzzles, 1);
      const g7p = m.guess_histogram.slice(7, 21).reduce((a, b) => a + b, 0) + m.guess_histogram[0];
      const counts = [
        m.guess_histogram[1], m.guess_histogram[2], m.guess_histogram[3],
        m.guess_histogram[4], m.guess_histogram[5], m.guess_histogram[6], g7p
      ];
      return {{
        name: m.algorithm_name,
        x: distBuckets,
        y: counts.map(c => (c * 100.0) / denom),
        type: 'bar',
        marker: {{ color: PALETTE[idx % PALETTE.length] }}
      }};
    }});
    Plotly.newPlot('chart-guess-dist', distTraces, {{
      ...baseLayout,
      barmode: 'group',
      xaxis: {{ title: 'Turns to Solve', gridcolor: '#334155' }},
      yaxis: {{ title: 'Percentage of Puzzles (%)', gridcolor: '#334155' }}
    }}, {{ responsive: true }});

    // Chart 2: Cumulative Win-Rate / Survival Curve
    const turns12 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    const survivalTraces = DATA.metrics.map((m, idx) => ({{
      name: m.algorithm_name,
      x: turns12,
      y: DATA.cumulative_win_pct[idx],
      type: 'scatter',
      mode: 'lines+markers',
      line: {{ width: 2.5, color: PALETTE[idx % PALETTE.length] }}
    }}));
    Plotly.newPlot('chart-survival', survivalTraces, {{
      ...baseLayout,
      xaxis: {{ title: 'Turn t', dtick: 1, gridcolor: '#334155' }},
      yaxis: {{ title: 'Cumulative Solved (%)', range: [0, 105], gridcolor: '#334155' }},
      shapes: [{{
        type: 'line',
        x0: 6, x1: 6, y0: 0, y1: 100,
        line: {{ color: '#ef4444', width: 2, dash: 'dash' }}
      }}]
    }}, {{ responsive: true }});

    // Chart 3: Candidate Pool Reduction Curve (Log-Scale)
    const turns10 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const candTraces = DATA.metrics.map((m, idx) => ({{
      name: m.algorithm_name,
      x: turns10,
      y: DATA.candidate_reduction_curve[idx],
      type: 'scatter',
      mode: 'lines+markers',
      line: {{ width: 2.5, color: PALETTE[idx % PALETTE.length] }}
    }}));
    Plotly.newPlot('chart-candidates', candTraces, {{
      ...baseLayout,
      xaxis: {{ title: 'Turn t', dtick: 1, gridcolor: '#334155' }},
      yaxis: {{ title: 'Population Mean E[|C_t|] (log10)', type: 'log', gridcolor: '#334155' }}
    }}, {{ responsive: true }});

    // Chart 4: Speed vs. Accuracy Pareto Frontier
    const paretoTraces = DATA.metrics.map((m, idx) => ({{
      name: m.algorithm_name,
      x: [Math.max(m.amortized_us_per_puzzle, 0.01)],
      y: [m.mean_guesses],
      text: [m.algorithm_name],
      textposition: 'top center',
      mode: 'markers+text',
      type: 'scatter',
      marker: {{ size: 14, color: PALETTE[idx % PALETTE.length] }},
      hovertemplate: `<b>${{m.algorithm_name}}</b><br>Mean Turns: ${{m.mean_guesses.toFixed(3)}}<br>Win<=6: ${{m.win_rate_6.toFixed(2)}}%<br>Time/Puzzle: ${{m.amortized_us_per_puzzle.toFixed(1)}} µs<extra></extra>`
    }}));
    Plotly.newPlot('chart-pareto', paretoTraces, {{
      ...baseLayout,
      xaxis: {{ title: 'Amortized Time per Puzzle (µs, log10)', type: 'log', gridcolor: '#334155' }},
      yaxis: {{ title: 'Mean Turns (Lower is Better)', gridcolor: '#334155' }}
    }}, {{ responsive: true }});

    // Chart 5: Hardest Words Heatmap
    const heatmapTrace = [{{
      x: DATA.hardest_words,
      y: DATA.metrics.map(m => m.algorithm_name),
      z: DATA.hardest_turns_z,
      text: DATA.hardest_hover_text,
      hoverinfo: 'text',
      type: 'heatmap',
      colorscale: 'YlOrRd'
    }}];
    Plotly.newPlot('chart-heatmap', heatmapTrace, {{
      ...baseLayout,
      margin: {{ t: 24, r: 24, b: 80, l: 210 }},
      xaxis: {{ title: 'Hardest Target Words (Highest Mean Turns)', tickangle: -45 }},
      yaxis: {{ automargin: true }}
    }}, {{ responsive: true }});
  </script>
</body>
</html>
"#,
        mode_str = mode_str,
        num_targets = results.num_targets,
        beam_width = results.beam_width,
        seed = results.seed,
        table_rows = table_rows,
        embedded_json = embedded_json,
    );

    fs::write(path, html)
}

/// Exports all 4 standard benchmark report artifacts (`summary.csv`, `summary.json`,
/// `traces.csv`, and `report.html`) into `output_dir`.
pub fn export_all_reports(results: &BenchmarkResults, output_dir: &Path) -> io::Result<()> {
    fs::create_dir_all(output_dir)?;
    write_summary_csv(results, &output_dir.join("summary.csv"))?;
    write_summary_json(results, &output_dir.join("summary.json"))?;
    write_traces_csv(results, &output_dir.join("traces.csv"))?;
    write_html_report(results, &output_dir.join("report.html"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::WordEntry;
    use crate::engine::{PatternMatrix, WIN_PATTERN};
    use crate::sim::{run_benchmark, BenchmarkConfig};
    use crate::solvers::{AlgorithmId, SolverTables};

    fn sample_benchmark_results() -> (Dictionary, BenchmarkResults) {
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
        let cfg = BenchmarkConfig {
            algorithms: AlgorithmId::ALL.to_vec(),
            samples: Some(15),
            seed: 42,
            hard_mode: false,
            beam_width: 8,
            show_progress: false,
        };
        let res = run_benchmark(&dict, &matrix, &tables, &cfg);
        (dict, res)
    }

    #[test]
    fn test_terminal_report_and_puzzle_traces_strictly_within_80_columns() {
        let (dict, mut results) = sample_benchmark_results();

        // Also inject extreme metric values (100% win rate, >=10 mean/sd/pct, >1000s time, unsolved_at_20 > 0)
        // to exercise every formatting branch and verify all lines stay <= 80 columns.
        if let Some(first) = results.metrics.first_mut() {
            first.unsolved_at_20 = 2;
            first.mean_guesses = 12.345;
            first.std_dev_guesses = 11.23;
            first.median_guesses = 11.0;
            first.p99_guesses = 20.0;
            first.total_time_ms = 1_500_000.0;
            first.mean_candidates_by_turn[0] = 14855.0;
            first.mean_candidates_by_turn[1] = 245.6;
        }
        if let Some(second) = results.metrics.get_mut(1) {
            second.win_rate_6 = 95.4;
            second.total_time_ms = 250_000.0;
        }

        let report_str = format_terminal_report(&results);
        assert!(report_str.contains("AGGREGATE PERFORMANCE SUMMARY"));
        assert!(report_str.contains("GUESS COUNT DISTRIBUTION HISTOGRAMS"));
        assert!(report_str.contains("POPULATION MEAN REMAINING CANDIDATES"));

        for (line_no, line) in report_str.lines().enumerate() {
            let width = line.chars().count();
            assert!(
                width <= MAX_TERMINAL_WIDTH,
                "Terminal report line {} exceeded 80 columns ({} chars): {:?}",
                line_no + 1,
                width,
                line
            );
        }

        // Verify every puzzle trace across all 6 algorithms formats within <= 80 columns.
        for traces in &results.traces_by_algorithm {
            for tr in traces {
                let formatted = format_puzzle_trace(&dict, tr);
                for (line_no, line) in formatted.lines().enumerate() {
                    let width = line.chars().count();
                    assert!(
                        width <= MAX_TERMINAL_WIDTH,
                        "Puzzle trace line {} exceeded 80 columns ({} chars): {:?}",
                        line_no + 1,
                        width,
                        line
                    );
                }
            }
        }

        // Also test formatting an unsolved puzzle trace.
        let unsolved_trace = PuzzleTrace {
            target_id: 0,
            target_word: dict.get_str(0).to_string(),
            algorithm: AlgorithmId::Level4Minimax,
            turns: 20,
            won_in_6: false,
            solved: false,
            guesses: vec![0, 1],
            guess_words: vec![dict.get_str(0).to_string(), dict.get_str(1).to_string()],
            patterns: vec![0, WIN_PATTERN],
            candidates_before_turn: vec![41, 10],
        };
        let unsolved_fmt = format_puzzle_trace(&dict, &unsolved_trace);
        assert!(unsolved_fmt.contains("Unsolved after 20 turns"));
        for line in unsolved_fmt.lines() {
            assert!(line.chars().count() <= MAX_TERMINAL_WIDTH);
        }
    }

    #[test]
    fn test_export_all_reports_csv_json_and_5_chart_html() {
        let (_dict, results) = sample_benchmark_results();
        let out_dir = std::env::temp_dir().join("wordle_mc_test_reports");
        let _ = fs::remove_dir_all(&out_dir);

        export_all_reports(&results, &out_dir).expect("export_all_reports should succeed");

        let summary_csv = fs::read_to_string(out_dir.join("summary.csv")).unwrap();
        assert!(summary_csv.contains("level,algorithm_slug,algorithm_name"));
        assert_eq!(summary_csv.lines().count(), 1 + results.metrics.len());

        let summary_json = fs::read_to_string(out_dir.join("summary.json")).unwrap();
        let parsed_json: serde_json::Value = serde_json::from_str(&summary_json).unwrap();
        assert_eq!(parsed_json["num_targets"], results.num_targets);
        assert_eq!(
            parsed_json["metrics"].as_array().unwrap().len(),
            results.metrics.len()
        );

        let traces_csv = fs::read_to_string(out_dir.join("traces.csv")).unwrap();
        assert!(traces_csv.contains("target_id,target,algorithm_level,algorithm,turns"));
        assert_eq!(
            traces_csv.lines().count(),
            1 + results.num_targets * results.metrics.len()
        );

        let report_html = fs::read_to_string(out_dir.join("report.html")).unwrap();
        assert!(report_html.contains("https://cdn.plot.ly/plotly-2.35.2.min.js"));
        assert!(report_html.contains("chart-guess-dist"));
        assert!(report_html.contains("chart-survival"));
        assert!(report_html.contains("chart-candidates"));
        assert!(report_html.contains("chart-pareto"));
        assert!(report_html.contains("chart-heatmap"));

        let _ = fs::remove_dir_all(&out_dir);
    }
}
