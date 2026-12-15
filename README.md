# rust-chess-engine

A UCI chess engine written from scratch in Rust, with no dependencies outside the standard
library. It pairs a fast alpha-beta search with an NNUE (efficiently updatable neural network)
evaluation. No network weights ship with it: out of the box it uses a hand-written evaluation,
and you can load your own trained network with the `EvalFile` option.

## Features

- **Board and move generation** (`core`): bitboards, magic bitboards for sliding pieces (magic
  numbers found by its own search), legal move generation, FEN, UCI move notation, Zobrist
  hashing, static exchange evaluation. Verified with perft against the standard test positions.
- **Search** (`search`): iterative deepening, principal variation search, aspiration windows,
  quiescence search, transposition table, null-move pruning, late move reductions, futility
  pruning, killer and history move ordering, repetition and fifty-move detection.
- **Multithreading:** Lazy SMP. Every thread runs the same iterative deepening, and they share
  one lock-free transposition table (each 16-byte slot is two atomic words, `key ^ data` and
  `data`, so a torn write is detected instead of returning a wrong entry).
- **Time management** for sudden death, increment and moves-to-go, with a configurable
  `MoveOverhead` for network lag in online play.
- **Evaluation** (`nnue`): an NNUE with incrementally updated accumulators, or the hand-written
  material and piece-square evaluation in `search/src/eval.rs`.

## Building

Needs a recent stable Rust (1.88 or newer).

```sh
cargo build --release
# For the best speed on your own machine:
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The engine binary is `target/release/chessbot` (`chessbot.exe` on Windows). Point any UCI GUI
(Cute Chess, Arena, BanksiaGUI, ...) or a bot client at it.

```sh
cargo test                       # unit and integration tests
cargo test --release -- --ignored  # slow tests: full perft, long timed self-play games
./target/release/chessbot bench  # fixed-depth node count and speed
```

## UCI options

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | Transposition table size in MB (1-16384) |
| `Threads` | 1 | Search threads (1-64) |
| `MoveOverhead` | 200 | Milliseconds kept back each move for lag (0-5000) |
| `EvalFile` | `pst` | `pst` for the hand-written evaluation, or a path to a network file |

## The network

```
768 inputs ─► 256 (feature transformer, shared) ─► SCReLU ─┐
  (one set per perspective: side to move, other side)       ├─► 1 output (centipawns)
768 inputs ─► 256 ──────────────────────────────── SCReLU ─┘
```

- **Inputs:** 768 binary features per perspective, one per (piece colour relative to the
  perspective, piece type, square): `index = rel_color * 384 + piece_type * 64 + rel_square`,
  where `rel_color` is 0 for the perspective's own pieces and `rel_square` is the square
  (a1 = 0 ... h8 = 63) flipped vertically (`sq ^ 56`) for Black's perspective. Piece types:
  pawn 0, knight 1, bishop 2, rook 3, queen 4, king 5.
- **Hidden layer:** one 768→256 feature transformer shared by both perspectives, plus a bias.
  A move changes only 2-4 features, so the accumulators are updated by adding and subtracting
  weight columns instead of being recomputed.
- **Activation:** SCReLU, `clamp(x, 0, 1)^2`.
- **Output:** `out_w · concat(screlu(acc_side_to_move), screlu(acc_other)) + out_b`.

### File format (all little-endian)

| Bytes | Content |
|---|---|
| 0-3 | magic `CBNN` |
| 4-23 | u32 format version (1), hidden size (256), QA (255), QB (64), scale (400) |
| next | `ft_w`: i16 × 768 × 256, feature-major (all 256 weights of feature 0, then feature 1, ...) |
| next | `ft_b`: i16 × 256 |
| next | `out_w`: i16 × 512 (first 256 for the side to move) |
| last 4 | `out_b`: i32 |

Quantization: feature transformer weights and biases are scaled by QA = 255, output weights by
QB = 64 (keep the float output weights within about ±1.98 so they quantize below 127), and the
output bias by QA × QB. The engine computes

```
sum  = Σ clamp(acc_stm, 0, QA)² · out_w[..256] + Σ clamp(acc_other, 0, QA)² · out_w[256..]
eval = (sum / QA + out_b) × 400 / (QA × QB)      // centipawns, side to move
```

so a network trained to predict `sigmoid(eval / K)` with outputs scaled by 400 can be exported
straight into this format. To check an exported network against evaluations from your trainer:

```sh
CB_NET=my.nnue CB_VECTORS=my.vectors.json cargo test -p cb-nnue -- --ignored external_net
```

where the vectors file is `[{"fen": "...", "eval": N}, ...]`.

## Layout

| Crate | Package | Contents |
|---|---|---|
| `core/` | `cb-core` | Board representation, move generation, FEN, notation, perft, SEE |
| `nnue/` | `cb-nnue` | Network loading and incremental evaluation |
| `search/` | `cb-search` | Search, hand-written evaluation, move ordering, time management, transposition table |
| `uci/` | `cb-uci` | The `chessbot` UCI program and `bench` |
