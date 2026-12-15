//! Perft: count the leaf nodes of the legal-move tree to a fixed depth. The counts for the
//! standard test positions are published, so any difference means a move-generation bug.

use crate::moves::Move;
use crate::position::Position;

/// Number of legal move sequences of length `depth` from `pos` (1 for depth 0).
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = pos.legal_moves();
    if depth == 1 {
        return moves.len() as u64; // bulk counting: no need to make the last move
    }
    let mut nodes = 0;
    for &m in &moves {
        let undo = pos.make_move(m);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(m, undo);
    }
    nodes
}

/// Perft for each root move separately, to find which move's subtree has the wrong count.
pub fn perft_divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    assert!(depth >= 1, "divide needs depth >= 1");
    let moves = pos.legal_moves();
    let mut out = Vec::with_capacity(moves.len());
    for &m in &moves {
        let undo = pos.make_move(m);
        out.push((m, perft(pos, depth - 1)));
        pos.unmake_move(m, undo);
    }
    out
}
