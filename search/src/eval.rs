//! Baseline hand-written evaluation: material plus piece-square terms, tapered between
//! middlegame and endgame. All numbers are our own, derived from simple chess principles.
//! A loaded NNUE network replaces this behind the same `evaluate` signature.

use cb_core::{Bitboard, Color, Piece, PieceType, Position};
use std::sync::OnceLock;

/// Game phase weights: knight 1, bishop 1, rook 2, queen 4 (24 = all pieces on the board).
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;

/// Bonus for the side to move.
const TEMPO: i32 = 10;
const BISHOP_PAIR: (i32, i32) = (25, 40);
const DOUBLED_PAWN: (i32, i32) = (10, 15);

/// (middlegame, endgame) material values in centipawns.
const MATERIAL: [(i32, i32); 6] = [
    (100, 110),  // pawn
    (320, 300),  // knight
    (335, 325),  // bishop
    (500, 540),  // rook
    (960, 1000), // queen
    (0, 0),      // king
];

struct Tables {
    /// `[Piece::index()][square]`, already including material and the sign-free PST value.
    mg: [[i32; 64]; 12],
    eg: [[i32; 64]; 12],
}

/// Positional value of `pt` on a square seen from its owner's side (`r` = 0 is the owner's
/// back rank). Returns (middlegame, endgame).
fn positional(pt: PieceType, f: i32, r: i32) -> (i32, i32) {
    // 0 on the edge ... 6 on the four central squares.
    let c = 7 - (2 * f - 7).abs().max((2 * r - 7).abs());
    let file_c = f.min(7 - f); // 0 on the a/h files ... 3 on the d/e files
    match pt {
        PieceType::Pawn => {
            let adv = (r - 1).max(0);
            let mut mg = 2 * adv * adv;
            let mut eg = 4 * adv * adv;
            if (2..=4).contains(&r) {
                mg += match f {
                    3 | 4 => 10,
                    2 | 5 => 4,
                    _ => 0,
                };
            }
            if f == 0 || f == 7 {
                mg -= 6;
                eg -= 2;
            }
            (mg, eg)
        }
        PieceType::Knight => {
            let back = if r == 0 { 6 } else { 0 };
            (6 * c - 18 - back, 5 * c - 15)
        }
        PieceType::Bishop => {
            let back = if r == 0 { 8 } else { 0 };
            (3 * c - 9 - back, 3 * c - 9)
        }
        PieceType::Rook => {
            let seventh = r == 6;
            (
                3 * file_c - 4 + if seventh { 18 } else { 0 },
                2 * file_c + if seventh { 25 } else { 0 },
            )
        }
        PieceType::Queen => (c - 3, 2 * c - 6),
        PieceType::King => {
            let home = if r == 0 { 22 } else { 0 };
            let castled = if r == 0 && matches!(f, 1 | 2 | 6) {
                10
            } else {
                0
            };
            (-6 * c + home + castled, 7 * c - 15)
        }
    }
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut t = Tables {
            mg: [[0; 64]; 12],
            eg: [[0; 64]; 12],
        };
        for color in Color::ALL {
            for pt in PieceType::ALL {
                let piece = Piece::new(color, pt).index();
                for sq in 0..64usize {
                    // Mirror the board for Black so both sides share one description.
                    let rel = if color == Color::White { sq } else { sq ^ 56 };
                    let (f, r) = ((rel & 7) as i32, (rel >> 3) as i32);
                    let (pmg, peg) = positional(pt, f, r);
                    let (mmg, meg) = MATERIAL[pt.index()];
                    t.mg[piece][sq] = mmg + pmg;
                    t.eg[piece][sq] = meg + peg;
                }
            }
        }
        t
    })
}

/// Score in centipawns from the point of view of the side to move.
pub fn evaluate(pos: &Position) -> i32 {
    let t = tables();
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0;
    for color in Color::ALL {
        let ci = color.index();
        for pt in PieceType::ALL {
            let piece = Piece::new(color, pt).index();
            let bb = pos.pieces_of(color, pt);
            phase += PHASE_WEIGHT[pt.index()] * bb.count() as i32;
            for sq in bb {
                mg[ci] += t.mg[piece][sq.index()];
                eg[ci] += t.eg[piece][sq.index()];
            }
        }
        if pos.pieces_of(color, PieceType::Bishop).count() >= 2 {
            mg[ci] += BISHOP_PAIR.0;
            eg[ci] += BISHOP_PAIR.1;
        }
        let pawns = pos.pieces_of(color, PieceType::Pawn);
        for file in 0..8u8 {
            let on_file = (pawns & Bitboard::file_mask(file)).count() as i32;
            if on_file > 1 {
                mg[ci] -= (on_file - 1) * DOUBLED_PAWN.0;
                eg[ci] -= (on_file - 1) * DOUBLED_PAWN.1;
            }
        }
    }
    let phase = phase.min(MAX_PHASE);
    let mg_score = mg[0] - mg[1];
    let eg_score = eg[0] - eg[1];
    let white_pov = (mg_score * phase + eg_score * (MAX_PHASE - phase)) / MAX_PHASE;
    match pos.side_to_move {
        Color::White => white_pov + TEMPO,
        Color::Black => -white_pov + TEMPO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cb_core::rng::SplitMix64;
    use cb_core::testpos::TEST_FENS;

    #[test]
    fn start_position_is_balanced() {
        let score = evaluate(&Position::startpos());
        assert!(score.abs() <= 30, "start position scored {score}");
    }

    #[test]
    fn a_clean_extra_queen_is_worth_a_lot() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert!(evaluate(&pos) > 700, "{}", evaluate(&pos));
        // Same position with Black to move: the side to move is the one without the queen.
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1").unwrap();
        assert!(evaluate(&pos) < -700, "{}", evaluate(&pos));
    }

    #[test]
    fn evaluation_is_color_symmetric() {
        let mut rng = SplitMix64::new(77);
        let mut positions: Vec<Position> = TEST_FENS
            .iter()
            .map(|f| Position::from_fen(f).unwrap())
            .collect();
        // Fourteen more positions taken from random games.
        'outer: for i in 0.. {
            let mut pos = Position::from_fen(TEST_FENS[i % TEST_FENS.len()]).unwrap();
            for _ in 0..(10 + rng.below(40)) {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    continue 'outer;
                }
                pos.make_move(moves[rng.below(moves.len() as u64) as usize]);
            }
            positions.push(pos);
            if positions.len() >= 20 {
                break;
            }
        }
        for pos in &positions {
            let flipped = pos.color_flipped();
            assert_eq!(evaluate(pos), evaluate(&flipped), "{}", pos.to_fen());
            // Flipping twice gets back the original.
            assert_eq!(&flipped.color_flipped(), pos);
        }
    }

    #[test]
    fn material_dominates_position() {
        // Up a rook but badly placed pieces still beats an even position.
        let up_a_rook = Position::from_fen("r3k3/8/8/8/8/8/8/R3K2R w - - 0 1").unwrap();
        assert!(evaluate(&up_a_rook) > 400);
    }

    #[test]
    fn central_knight_beats_rim_knight() {
        let center = Position::from_fen("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1").unwrap();
        let rim = Position::from_fen("4k3/8/8/8/8/8/8/N3K3 w - - 0 1").unwrap();
        assert!(evaluate(&center) > evaluate(&rim));
    }

    #[test]
    fn advanced_pawns_are_worth_more_in_the_endgame() {
        let far = Position::from_fen("8/4P3/8/8/8/8/8/k1K5 w - - 0 1").unwrap();
        let near = Position::from_fen("8/8/8/8/8/8/4P3/k1K5 w - - 0 1").unwrap();
        assert!(evaluate(&far) >= evaluate(&near) + 90);
    }
}
