# kuroobi-chess (chess engine for tinyai.run)

## Language

- Everything committed is written in English: code, identifiers, comments, doc comments, string literals and program output, documents (README, CLAUDE.md), CI, and commit messages.
- Do not leave any other language in committed files. Check before committing:
  `git grep -IlP '[\x{3000}-\x{30FF}\x{4E00}-\x{9FFF}\x{FF00}-\x{FFEF}]'` must print nothing (also check the commit message).

## Measuring

- tinyai.run's time control counts executed WASM instructions, not wall-clock time (100 ms per move = 4 billion instructions).
  Compare speed by instruction count, never by run time. Native nps is not used for decisions.
- Measure instructions with `wasihost/target/release/wasihost <engine.wasm> --report`. Its clock is also derived from the instruction count.
  - wasihost instruments the WASM and counts with the instruction weights of spec §4 (call 4, i32 division 16, SIMD per lane, etc.; `wasihost/src/meter.rs`).
  - SIMD does not make things faster (i16x8.add costs 8, a one-input byte shuffle 6.25).
  - Memory is charged from the same clock. In chess the linear memory plus the code part is rounded up to 64 KiB, scaled by 182,250 / 56,088 and rounded up again;
    up to 256 KiB is free, and every further 64 KiB costs about 1.2% of the time (`weight()` in `wasihost/src/main.rs`).
    Every table, the stack size and the code size are part of this budget.
  - Fixed depth: `echo "bench 10" | wasihost <engine.wasm> --report` gives node and instruction counts. A change that must not alter behavior must keep the node count identical.
  - Per-function weights: build with symbol names kept (`CARGO_PROFILE_RELEASE_STRIP=false`) and run with `WASIHOST_PROF=1`.
    Per-block weights inside a function: `WASIHOST_BPROF=<part of the function name>`. Weighted instruction listing of a function: `wasihost x.wasm --dump <part of the function name>`.
- Build the WASM with `cargo build --release --target wasm32-wasip1 --bin kuroobi`, then strip zero runs from the data segments with `wasihost <in.wasm> --strip-zeros <out.wasm>`.
- Acceptance:
  - An optimization that does not change the search (`bench` node count identical) is accepted without games if it reduces instructions.
  - A change that alters the search (pruning, transposition table, move ordering, evaluation, table sizes, ...) is checked with games on the instruction clock
    (`referee` with `wasihost <wasm> --enforce` as the engines). Only try changes likely to matter; 80 games are enough.
    Do not chase differences of a few percent one by one with more games.
  - A change that is clearly stronger by reasoning goes in without measurement.
  - Watch games in progress and stop as soon as the difference is clear. Run several trials concurrently (the clock is instruction based, so parallel runs give the same results).
  - Once a trial is decided, carry it through to the end, including investigating bugs and the next trial, without stopping to ask.

## Verification

- After touching the board or move generation, run `engine/target/release/verify 100 5` (checks against the independent rules implementation in `referee/src/rules.rs` and known perft values).
  Run it with a debug build too (`engine/target/debug/verify 20 3`), so the `debug_assert`s are exercised.
- After touching the search, run `echo "bench 7" | engine/target/debug/kuroobi` once: tables are indexed without bounds checks in release builds, and the debug build checks them.

## NNUE training

- Training requires a GPU. Do not train on CPU only.

## Licenses

- The repository is GPL-3.0. `referee/src/rules.rs` is based on the tinyai.run chess starter and stays MIT: keep its SPDX line and the pointer to `referee/LICENSE-MIT`.

## Other

- Put scratch files, scripts and measurement results in `tmp/`, which is not tracked.
- Rules that depend on the local environment go in `CLAUDE.local.md`, which is not tracked.
