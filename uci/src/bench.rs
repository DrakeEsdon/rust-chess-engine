//! `bench`: search a fixed set of positions to a fixed depth and report the total node count
//! (which changes only when search behaviour changes) and the speed.

use cb_core::Position;
use cb_nnue::Network;
use cb_search::{SearchLimits, Searcher};
use std::sync::Arc;
use std::time::Instant;

/// Default depth, chosen so the whole bench takes well under 30 s in a release build
/// (depth 7 takes about 8 s without pruning; much less with it).
pub const DEFAULT_DEPTH: u32 = 7;

pub const POSITIONS: &[&str] = &[
    // The start position and the five perft positions.
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    // Openings.
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 0 5",
    // Middlegames.
    "r2q1rk1/ppp2ppp/2n1bn2/3pp3/1bB1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "2r3k1/pp3ppp/8/8/8/8/PP3PPP/2R3K1 w - - 0 1",
    "4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    // Endgames.
    "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1",
    "8/8/8/3k4/8/3K4/3P4/8 b - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/8/3k4/8/3N4/8/3K4/8 w - - 0 1",
    "8/8/3k4/8/8/2B5/3K4/8 w - - 0 1",
    "8/8/8/8/8/2k5/1p6/1K1Q4 w - - 0 1",
    // Tactics: mates, promotions, castling, being in check.
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "6k1/8/8/8/8/8/1R6/R5K1 w - - 0 1",
    "8/P6k/8/8/8/8/p6K/8 w - - 0 1",
    "8/8/8/8/8/8/6k1/4K2R w K - 0 1",
    "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
    "6k1/1b6/8/8/8/5q2/6PP/7K w - - 0 1",
];

/// Runs the bench. Returns (total nodes, nodes per second).
pub fn run(depth: u32, net: Option<Arc<Network>>) -> (u64, u64) {
    let mut searcher = Searcher::new(16);
    searcher.set_network(net);
    let start = Instant::now();
    let mut nodes = 0;
    for fen in POSITIONS {
        searcher.clear();
        let pos = Position::from_fen(fen).expect("bench FEN is valid");
        let result = searcher.search(&pos, &[], SearchLimits::depth(depth), &mut |_| {});
        nodes += result.nodes;
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    (nodes, nodes * 1000 / ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bench_position_is_valid_and_not_illegal() {
        for fen in POSITIONS {
            let pos = Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
            // The side that just moved must not have left its own king attacked.
            let them = pos.side_to_move.flip();
            assert!(
                !pos.is_square_attacked(pos.king_square(them), pos.side_to_move),
                "illegal position (opponent king attacked): {fen}"
            );
        }
    }

    #[test]
    fn node_count_is_deterministic() {
        let (a, _) = run(3, None);
        let (b, _) = run(3, None);
        assert_eq!(a, b);
        assert!(a > 1000);
    }
}
