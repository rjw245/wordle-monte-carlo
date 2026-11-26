#!/usr/bin/env zsh
set -euo pipefail

ROOT="${0:A:h:h}"
cd "$ROOT"

mkdir -p "$ROOT/target/tmp" "$ROOT/target/cov"
find "$ROOT/target/cov" -name '*.profraw' -delete
rm -f "$ROOT/target/cov/wordle.profdata"

export TMPDIR="$ROOT/target/tmp"
export LLVM_PROFILE_FILE="$ROOT/target/cov/wordle-%p-%m.profraw"
export RUSTFLAGS="-C instrument-coverage"

cargo test --offline --target-dir "$ROOT/target/cov-build"

xcrun llvm-profdata merge -sparse "$ROOT/target/cov"/*.profraw -o "$ROOT/target/cov/wordle.profdata"
BIN=$(find "$ROOT/target/cov-build/debug/deps" -maxdepth 1 -type f -perm +111 -name 'wordle_mc-*' | head -n 1)

echo ""
echo "=== LLVM CODE COVERAGE REPORT ==="
xcrun llvm-cov report "$BIN" \
  --instr-profile="$ROOT/target/cov/wordle.profdata" \
  --ignore-filename-regex='/.cargo/|/rustc/'
