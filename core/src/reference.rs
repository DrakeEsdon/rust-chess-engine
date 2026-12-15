//! A deliberately simple, slow, independent move generator used only to cross-check the
//! fast one. It works on a plain 64-square array: no bitboards, no magic tables, and its own
//! attack test. Only types, flags and position fields are shared with the real generator.

use crate::moves::{flag, Move};
use crate::position::Position;
use crate::types::{CastlingRights, Color, Piece, PieceType, Square};

type Board = [Option<Piece>; 64];

const KNIGHT_STEPS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_STEPS: [(i32, i32); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];
const ORTHOGONAL: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const DIAGONAL: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn on_board(f: i32, r: i32) -> bool {
    (0..8).contains(&f) && (0..8).contains(&r)
}

fn idx(f: i32, r: i32) -> usize {
    (r * 8 + f) as usize
}

fn square(f: i32, r: i32) -> Square {
    Square::new(f as u8, r as u8)
}

/// Is square `(f, r)` attacked by any piece of color `by`?
fn attacked(board: &Board, f: i32, r: i32, by: Color) -> bool {
    let is = |ff: i32, rr: i32, pt: PieceType| {
        on_board(ff, rr) && board[idx(ff, rr)] == Some(Piece::new(by, pt))
    };
    for (df, dr) in KNIGHT_STEPS {
        if is(f + df, r + dr, PieceType::Knight) {
            return true;
        }
    }
    for (df, dr) in KING_STEPS {
        if is(f + df, r + dr, PieceType::King) {
            return true;
        }
    }
    // A `by` pawn attacks diagonally forward, so it stands one rank behind (from its side).
    let pawn_rank = if by == Color::White { r - 1 } else { r + 1 };
    if is(f - 1, pawn_rank, PieceType::Pawn) || is(f + 1, pawn_rank, PieceType::Pawn) {
        return true;
    }
    let ray_hits = |dirs: &[(i32, i32); 4], slider: PieceType| {
        for &(df, dr) in dirs {
            let (mut ff, mut rr) = (f + df, r + dr);
            while on_board(ff, rr) {
                if let Some(p) = board[idx(ff, rr)] {
                    if p.color == by && (p.piece_type == slider || p.piece_type == PieceType::Queen)
                    {
                        return true;
                    }
                    break;
                }
                ff += df;
                rr += dr;
            }
        }
        false
    };
    ray_hits(&ORTHOGONAL, PieceType::Rook) || ray_hits(&DIAGONAL, PieceType::Bishop)
}

fn find_king(board: &Board, color: Color) -> (i32, i32) {
    for (i, slot) in board.iter().enumerate() {
        if *slot == Some(Piece::new(color, PieceType::King)) {
            return ((i % 8) as i32, (i / 8) as i32);
        }
    }
    panic!("no king on the board");
}

/// The board after playing `m` (plain array manipulation).
fn apply(board: &Board, m: Move) -> Board {
    let mut b = *board;
    let from = m.from();
    let to = m.to();
    let piece = b[from.index()].take().expect("move from an empty square");
    if m.is_en_passant() {
        b[idx(i32::from(to.file()), i32::from(from.rank()))] = None;
    }
    let placed = match m.promotion_piece() {
        Some(pt) => Piece::new(piece.color, pt),
        None => piece,
    };
    b[to.index()] = Some(placed);
    if m.is_castle() {
        let rank = i32::from(from.rank());
        let (rf, rt) = if to.file() == 6 { (7, 5) } else { (0, 3) };
        let rook = b[idx(rf, rank)].take();
        b[idx(rt, rank)] = rook;
    }
    b
}

fn pseudo_legal(pos: &Position) -> Vec<Move> {
    let board = &pos.mailbox;
    let us = pos.side_to_move;
    let them = us.flip();
    let mut out = Vec::new();

    for r in 0..8i32 {
        for f in 0..8i32 {
            let Some(piece) = board[idx(f, r)] else {
                continue;
            };
            if piece.color != us {
                continue;
            }
            let from = square(f, r);
            match piece.piece_type {
                PieceType::Pawn => {
                    let dir = if us == Color::White { 1 } else { -1 };
                    let start_rank = if us == Color::White { 1 } else { 6 };
                    let promo_rank = if us == Color::White { 7 } else { 0 };
                    let tr = r + dir;
                    if board[idx(f, tr)].is_none() {
                        if tr == promo_rank {
                            for fl in [
                                flag::PROMO_KNIGHT,
                                flag::PROMO_BISHOP,
                                flag::PROMO_ROOK,
                                flag::PROMO_QUEEN,
                            ] {
                                out.push(Move::new(from, square(f, tr), fl));
                            }
                        } else {
                            out.push(Move::new(from, square(f, tr), flag::QUIET));
                            if r == start_rank && board[idx(f, r + 2 * dir)].is_none() {
                                out.push(Move::new(
                                    from,
                                    square(f, r + 2 * dir),
                                    flag::DOUBLE_PUSH,
                                ));
                            }
                        }
                    }
                    for df in [-1, 1] {
                        let tf = f + df;
                        if !on_board(tf, tr) {
                            continue;
                        }
                        if let Some(target) = board[idx(tf, tr)] {
                            if target.color == them {
                                if tr == promo_rank {
                                    for fl in [
                                        flag::PROMO_CAPTURE_KNIGHT,
                                        flag::PROMO_CAPTURE_BISHOP,
                                        flag::PROMO_CAPTURE_ROOK,
                                        flag::PROMO_CAPTURE_QUEEN,
                                    ] {
                                        out.push(Move::new(from, square(tf, tr), fl));
                                    }
                                } else {
                                    out.push(Move::new(from, square(tf, tr), flag::CAPTURE));
                                }
                            }
                        }
                    }
                    if let Some(ep) = pos.ep_square {
                        if i32::from(ep.rank()) == tr && (i32::from(ep.file()) - f).abs() == 1 {
                            out.push(Move::new(from, ep, flag::EP_CAPTURE));
                        }
                    }
                }
                PieceType::Knight | PieceType::King => {
                    let steps = if piece.piece_type == PieceType::Knight {
                        &KNIGHT_STEPS
                    } else {
                        &KING_STEPS
                    };
                    for &(df, dr) in steps {
                        let (tf, tr) = (f + df, r + dr);
                        if !on_board(tf, tr) {
                            continue;
                        }
                        match board[idx(tf, tr)] {
                            None => out.push(Move::new(from, square(tf, tr), flag::QUIET)),
                            Some(t) if t.color == them => {
                                out.push(Move::new(from, square(tf, tr), flag::CAPTURE));
                            }
                            _ => {}
                        }
                    }
                }
                PieceType::Bishop | PieceType::Rook | PieceType::Queen => {
                    let mut dirs: Vec<(i32, i32)> = Vec::new();
                    if piece.piece_type != PieceType::Bishop {
                        dirs.extend(ORTHOGONAL);
                    }
                    if piece.piece_type != PieceType::Rook {
                        dirs.extend(DIAGONAL);
                    }
                    for (df, dr) in dirs {
                        let (mut tf, mut tr) = (f + df, r + dr);
                        while on_board(tf, tr) {
                            match board[idx(tf, tr)] {
                                None => out.push(Move::new(from, square(tf, tr), flag::QUIET)),
                                Some(t) => {
                                    if t.color == them {
                                        out.push(Move::new(from, square(tf, tr), flag::CAPTURE));
                                    }
                                    break;
                                }
                            }
                            tf += df;
                            tr += dr;
                        }
                    }
                }
            }
        }
    }

    // Castling.
    let rank = if us == Color::White { 0 } else { 7 };
    let (king_flag, queen_flag) = if us == Color::White {
        (CastlingRights::WK, CastlingRights::WQ)
    } else {
        (CastlingRights::BK, CastlingRights::BQ)
    };
    let rook = Some(Piece::new(us, PieceType::Rook));
    let free = |f: i32| board[idx(f, rank)].is_none();
    if board[idx(4, rank)] == Some(Piece::new(us, PieceType::King))
        && !attacked(board, 4, rank, them)
    {
        if pos.castling.has(king_flag)
            && board[idx(7, rank)] == rook
            && free(5)
            && free(6)
            && !attacked(board, 5, rank, them)
            && !attacked(board, 6, rank, them)
        {
            out.push(Move::new(
                square(4, rank),
                square(6, rank),
                flag::KING_CASTLE,
            ));
        }
        if pos.castling.has(queen_flag)
            && board[idx(0, rank)] == rook
            && free(1)
            && free(2)
            && free(3)
            && !attacked(board, 3, rank, them)
            && !attacked(board, 2, rank, them)
        {
            out.push(Move::new(
                square(4, rank),
                square(2, rank),
                flag::QUEEN_CASTLE,
            ));
        }
    }
    out
}

/// Every legal move of `pos`, found the slow way.
pub fn legal_moves(pos: &Position) -> Vec<Move> {
    let us = pos.side_to_move;
    pseudo_legal(pos)
        .into_iter()
        .filter(|&m| {
            let after = apply(&pos.mailbox, m);
            let (kf, kr) = find_king(&after, us);
            !attacked(&after, kf, kr, us.flip())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::testpos::TEST_FENS;

    /// Compares the two generators; returns a description of any difference.
    fn compare(pos: &Position) -> Option<String> {
        let mut fast: Vec<u16> = pos.legal_moves().iter().map(|m| m.0).collect();
        let mut slow: Vec<u16> = legal_moves(pos).iter().map(|m| m.0).collect();
        fast.sort_unstable();
        slow.sort_unstable();
        if fast == slow {
            return None;
        }
        let only_fast: Vec<Move> = fast
            .iter()
            .filter(|m| !slow.contains(m))
            .map(|&m| Move(m))
            .collect();
        let only_slow: Vec<Move> = slow
            .iter()
            .filter(|m| !fast.contains(m))
            .map(|&m| Move(m))
            .collect();
        Some(format!(
            "FEN {}\n  only in fast generator: {only_fast:?}\n  only in reference: {only_slow:?}",
            pos.to_fen()
        ))
    }

    /// Plays `games_per_start` random games from each start position, comparing the
    /// generators (and a few invariants) at every ply. Returns the number of positions.
    fn fuzz(games_per_start: usize, max_plies: usize, seed: u64) -> usize {
        let mut rng = SplitMix64::new(seed);
        let mut compared = 0;
        for fen in TEST_FENS {
            for _ in 0..games_per_start {
                let mut pos = Position::from_fen(fen).unwrap();
                for _ in 0..max_plies {
                    if let Some(diff) = compare(&pos) {
                        panic!("move generators disagree: {diff}");
                    }
                    assert_eq!(
                        pos.hash,
                        pos.compute_hash_from_scratch(),
                        "{}",
                        pos.to_fen()
                    );
                    let reparsed = Position::from_fen(&pos.to_fen()).unwrap();
                    assert_eq!(reparsed, pos, "FEN round trip changed {}", pos.to_fen());
                    compared += 1;
                    let moves = pos.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves[rng.below(moves.len() as u64) as usize];
                    pos.make_move(m);
                }
            }
        }
        compared
    }

    #[test]
    fn reference_agrees_on_the_test_positions() {
        for fen in TEST_FENS {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(compare(&pos), None);
        }
        assert_eq!(legal_moves(&Position::startpos()).len(), 20);
    }

    #[test]
    fn fuzz_480_games() {
        // 6 start positions x 80 games = 480 games in the normal test run.
        let n = fuzz(80, 300, 1);
        eprintln!("fuzz (normal): {n} positions compared, 0 mismatches");
        assert!(n > 10_000);
    }

    #[test]
    #[ignore = "slow: run with `cargo test --release -- --ignored --nocapture`"]
    fn fuzz_10000_games() {
        // 6 start positions; startpos gets 10,000 games as required, the rest 1,000 each.
        let mut rng = SplitMix64::new(99);
        let mut compared = 0usize;
        let mut games = 0usize;
        for (i, fen) in TEST_FENS.iter().enumerate() {
            let n = if i == 0 { 10_000 } else { 1_000 };
            for _ in 0..n {
                let mut pos = Position::from_fen(fen).unwrap();
                games += 1;
                for _ in 0..300 {
                    if let Some(diff) = compare(&pos) {
                        panic!("move generators disagree: {diff}");
                    }
                    assert_eq!(pos.hash, pos.compute_hash_from_scratch());
                    compared += 1;
                    let moves = pos.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    pos.make_move(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        eprintln!("fuzz (full): {games} games, {compared} positions compared, 0 mismatches");
    }
}
