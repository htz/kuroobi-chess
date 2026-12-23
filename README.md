# kuroobi-chess

<img src="docs/img/logo.svg" alt="kuroobi-chess logo" width="384">

[![tinyai.run](https://tinyai.run/e/kuroobi-chess/badge.svg)](https://tinyai.run/e/kuroobi-chess)

A chess engine that plays on [tinyai.run](https://tinyai.run). It is written in Rust, compiled to WASM (wasm32-wasip1), and speaks UCI.

tinyai.run's time control counts executed WASM instructions, not wall-clock time (100 ms per move = 4 billion instructions).
Memory is charged from the same clock: in chess, anything above 256 KiB of linear memory plus code makes every instruction weigh more.
Speed is therefore measured in instructions, and the engine is built to keep both the instruction cost per node and its memory small.

## Layout

| Path | Contents |
|---|---|
| `engine/` | The engine (library `kuroobi` and the UCI executable) |
| `engine/src/bin/verify.rs` | Checks board, move generation, make/unmake, keys and check detection against the referee's independent rules implementation, and perft against known values |
| `engine/src/bin/evalconv.rs` | Converts evaluated positions (JSON lines) into training records |
| `nnue/` | Evaluation weights (`net.bin`) and the training script (`train.py`) |
| `referee/` | Referee that plays two UCI engines against each other and judges the game as the arena does |
| `wasihost/` | Runtime that counts WASM instructions with tinyai.run's weights and uses the count as the engine's clock |
| `tools/register.mjs` | Registration on tinyai.run |

### Engine modules (`engine/src`)

| Module | Contents |
|---|---|
| `bb` | Bitboards (a1 = bit 0, h8 = bit 63) and attack tables. Sliding attacks gather a line's occupancy with a multiplication and need only a 512-byte table |
| `types` | Pieces and moves |
| `pos` | Position, make/unmake, hash keys, attacks, checkers and pinned pieces, draws, exchange evaluation, move validation |
| `movegen` | Legal move generation (captures, quiets, evasions) |
| `unpack` | Expands the compressed weights (shared by the build script, which checks the round trip, and the engine) |
| `nnue` | Evaluation network: 768 inputs (color x piece x square) seen from each side, one hidden layer whose width comes from the embedded weights, outputs selected by the number of pieces. Only the inputs a move changes are updated |
| `tt` | Transposition table |
| `history` | Move statistics (for ordering and pruning) and static evaluation correction |
| `picker` | Move ordering |
| `search` | Search (iterative deepening with aspiration windows, quiescence search, pruning, extensions, LMR) |

## Build

```sh
# WASM for submission
cd engine
cargo build --release --target wasm32-wasip1 --bin kuroobi
../wasihost/target/release/wasihost target/wasm32-wasip1/release/kuroobi.wasm --strip-zeros ../kuroobi-chess.wasm

# Native (verification)
cargo build --release

# Runtime and referee
(cd ../wasihost && cargo build --release)
(cd ../referee && cargo build --release)
```

`--strip-zeros` removes runs of zeros from the WASM data segments (linear memory starts zeroed, so behavior does not change).

## Measuring

```sh
# Search 6 positions to a fixed depth and print node and instruction counts
echo "bench 10" | wasihost/target/release/wasihost kuroobi-chess.wasm --report

# Count the instructions of a perft
printf 'position startpos\nperft 5\n' | wasihost/target/release/wasihost kuroobi-chess.wasm --report
```

- `--report` prints instructions, memory (as counted by the arena), the memory weight and the weighted time on exit.
- A change that must not alter behavior is checked by an unchanged `bench` node count.
- `--enforce` stops the engine when a turn runs over its limit (`go movetime`, or 200 ms for startup, `uci` and `isready`), as the arena does.
- `WASIHOST_PROF=1` prints per-function weights, and `WASIHOST_BPROF=<part of a function name>` prints per-block weights inside a function.
  Build with symbol names kept (`CARGO_PROFILE_RELEASE_STRIP=false`).
- `wasihost <wasm> --dump <part of a function name>` prints the weighted instruction listing of a function.

## Games

```sh
referee/target/release/referee "<engine A>" "<engine B>" <games> <time per move in ms> [jobs]
```

- An engine is a command line, so a WASM engine on the instruction clock is `"wasihost/target/release/wasihost engine.wasm --enforce"`.
- The engines are restarted for every game, and colors alternate.
- The referee ends a game by checkmate, stalemate, insufficient material, threefold repetition, the 50-move rule, or at 256 plies. An illegal move, `bestmove 0000`, a crash or running over the time limit loses.
- `jobs` plays several games at once. Since the clock counts instructions, this does not change the results.
- Set `REFEREE_OPENINGS=<file>` to start game pairs from the openings in a file (one line of UCI moves each), and `REFEREE_PGN` to also print the moves.

## Verification

```sh
engine/target/release/verify 100 4
```

Plays games with random moves (100 here) and, for every position, compares the following against the independent rules implementation in `referee/src/rules.rs`:
board, hash keys, castling rights, check, pinned pieces, legal moves, generation by move type, make/unmake,
move validation, check-giving moves, exchange evaluation, and the detection of a move that repeats an earlier position.
It then checks perft against known values for six positions (4 is the depth).
Run it with a debug build too, so the `debug_assert`s are exercised.

## Training

Training needs a GPU (CUDA or Apple MPS).

```sh
# 1. Positions with evaluations: the Lichess evaluations database (CC0), as JSON lines
#    {"fen": ..., "evals": [{"pvs": [{"cp": ..., "line": ...}], "depth": ...}]}
#    The deepest evaluation is used. Positions in check, with a mate score, or whose best move is a capture
#    or promotion are skipped.
zstd -dc lichess_db_eval.jsonl.zst | engine/target/release/evalconv data/part0.rec

# 2. Train (hidden layer of 384, inputs mirrored by the file of the own king, 12 epochs)
#    and write the weights the engine embeds
python3 nnue/train.py --data 'data/*.rec' --hidden 384 --king-mirror --epochs 12 --out nnue/net.bin
```

- A record is 68 bytes: the 64 squares, the side to move, the evaluation in centipawns from the side to move, and the result
  of the game the position comes from (0 if unknown).
- `--result-weight 0.3` mixes the game result into the target for records that carry one. The embedded network was trained
  on the evaluation database first and then on 266 million positions from engine games with their results.
- `engine/target/release/datagen <out prefix> <threads> <nodes per move> <records per thread>` (build with `--features tune`)
  writes such records from games the engine plays against itself.
- The target is sigmoid(centipawns / 400). The script prints the validation loss per epoch, and at the end by number of pieces.
- The engine reads the width of the hidden layer from `nnue/net.bin`, so a network of another width needs no code change.
- The build script compresses the weights (Rice codes of the i16 values in groups of 64). The engine expands them in place at startup,
  which costs about 0.4 ms of the instruction clock. The memory in use is the same as without compression; only the file gets smaller.
- Compare networks by games on the instruction clock: a wider network evaluates better but costs instructions and memory.

## Registration

```sh
KUROOBI_KEY=<key file> KUROOBI_REGISTRATION=<prefix of the response file name> \
  node tools/register.mjs <wasm> <engine name> [--author <author>] [--parent <engine name>] [--dry]
```

- A key (Ed25519) is created if none exists.
- Register a new version under the same name with `--parent <same name>`.
- `--dry` only shows the statement to be signed, without sending it.
- Never commit the key or the registration response (it contains a token).

## License

[GPL-3.0](LICENSE).
