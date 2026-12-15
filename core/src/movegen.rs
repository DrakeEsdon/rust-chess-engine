//! Legal move generation.
//!
//! Approach: generate pseudo-legal moves, then keep only those that do not leave
//! our own king attacked. The legality test works on bitboards without making the move.

use crate::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
use crate::moves::{flag, Move, MoveList};
use crate::position::Position;
use crate::types::{Bitboard, CastlingRights, Color, PieceType, Square};

/// Appends every legal move of `pos` to `list`.
pub fn generate_legal(pos: &Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, false);
    for &m in &pseudo {
        if pos.leaves_king_safe(m) {
            list.push(m);
        }
    }
}

/// Appends the legal captures (including en passant) and queen promotions to `list`. Used by
/// quiescence search; when in check the search should use [`generate_legal`] instead.
pub fn generate_captures(pos: &Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, true);
    for &m in &pseudo {
        if pos.leaves_king_safe(m) {
            list.push(m);
        }
    }
}

impl Position {
    /// All legal moves in a fresh list.
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        generate_legal(self, &mut list);
        list
    }

    /// Whether the side to move is in check.
    pub fn in_check(&self) -> bool {
        let us = self.side_to_move;
        self.is_square_attacked(self.king_square(us), us.flip())
    }

    /// For a pseudo-legal move: does it leave the mover's own king safe? Computed from the
    /// occupancy after the move, without making it.
    pub(crate) fn leaves_king_safe(&self, m: Move) -> bool {
        let us = self.side_to_move;
        let them = us.flip();
        let from = m.from();
        let to = m.to();
        let mover = self
            .piece_at(from)
            .expect("a move must start on an occupied square")
            .piece_type;

        let mut occ = (self.occupied ^ from.bb()) | to.bb();
        let mut captured = Bitboard::EMPTY;
        if m.is_en_passant() {
            let victim = Square::new(to.file(), from.rank());
            occ &= !victim.bb();
            captured = victim.bb();
        } else if m.is_capture() {
            captured = to.bb();
        }
        let king_sq = if mover == PieceType::King {
            to
        } else {
            self.king_square(us)
        };
        !self.is_square_attacked_with(king_sq, them, occ, captured)
    }
}

/// Pseudo-legal generation. With `captures_only`, quiet moves are skipped except queen
/// promotions, and capture-promotions are limited to queen.
fn generate_pseudo_legal(pos: &Position, list: &mut MoveList, captures_only: bool) {
    let us = pos.side_to_move;
    let them = us.flip();
    let own = pos.occupied_by[us.index()];
    let enemy = pos.occupied_by[them.index()];
    let occ = pos.occupied;

    // Pawns.
    let (dir, start_rank, last_rank): (i8, u8, u8) = match us {
        Color::White => (1, 1, 7),
        Color::Black => (-1, 6, 0),
    };
    for from in pos.pieces_of(us, PieceType::Pawn) {
        let rank = from.rank();
        let to_rank = (rank as i8 + dir) as u8;
        let to = Square::new(from.file(), to_rank);
        if !occ.contains(to) {
            if to_rank == last_rank {
                list.push(Move::new(from, to, flag::PROMO_QUEEN));
                if !captures_only {
                    list.push(Move::new(from, to, flag::PROMO_ROOK));
                    list.push(Move::new(from, to, flag::PROMO_BISHOP));
                    list.push(Move::new(from, to, flag::PROMO_KNIGHT));
                }
            } else if !captures_only {
                list.push(Move::new(from, to, flag::QUIET));
                if rank == start_rank {
                    let to2 = Square::new(from.file(), (rank as i8 + 2 * dir) as u8);
                    if !occ.contains(to2) {
                        list.push(Move::new(from, to2, flag::DOUBLE_PUSH));
                    }
                }
            }
        }
        for to in pawn_attacks(us, from) & enemy {
            if to.rank() == last_rank {
                list.push(Move::new(from, to, flag::PROMO_CAPTURE_QUEEN));
                if !captures_only {
                    list.push(Move::new(from, to, flag::PROMO_CAPTURE_ROOK));
                    list.push(Move::new(from, to, flag::PROMO_CAPTURE_BISHOP));
                    list.push(Move::new(from, to, flag::PROMO_CAPTURE_KNIGHT));
                }
            } else {
                list.push(Move::new(from, to, flag::CAPTURE));
            }
        }
    }
    // En passant: our pawns that attack the en-passant square.
    if let Some(ep) = pos.ep_square {
        for from in pawn_attacks(them, ep) & pos.pieces_of(us, PieceType::Pawn) {
            list.push(Move::new(from, ep, flag::EP_CAPTURE));
        }
    }

    // Knights, bishops, rooks, queens, king.
    for pt in [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ] {
        for from in pos.pieces_of(us, pt) {
            let attacks = match pt {
                PieceType::Knight => knight_attacks(from),
                PieceType::Bishop => bishop_attacks(from, occ),
                PieceType::Rook => rook_attacks(from, occ),
                PieceType::Queen => queen_attacks(from, occ),
                _ => king_attacks(from),
            };
            let targets = if captures_only {
                attacks & enemy
            } else {
                attacks & !own
            };
            for to in targets {
                let f = if enemy.contains(to) {
                    flag::CAPTURE
                } else {
                    flag::QUIET
                };
                list.push(Move::new(from, to, f));
            }
        }
    }

    if !captures_only {
        generate_castling(pos, list);
    }
}

fn generate_castling(pos: &Position, list: &mut MoveList) {
    let us = pos.side_to_move;
    let them = us.flip();
    let (rank, king_right, queen_right) = match us {
        Color::White => (0u8, CastlingRights::WK, CastlingRights::WQ),
        Color::Black => (7u8, CastlingRights::BK, CastlingRights::BQ),
    };
    if !pos.castling.has(king_right) && !pos.castling.has(queen_right) {
        return;
    }
    let sq = |file: u8| Square::new(file, rank);
    let occ = pos.occupied;
    let attacked = |s: Square| pos.is_square_attacked(s, them);
    if attacked(sq(4)) {
        return; // cannot castle out of check
    }
    if pos.castling.has(king_right)
        && !occ.contains(sq(5))
        && !occ.contains(sq(6))
        && !attacked(sq(5))
        && !attacked(sq(6))
    {
        list.push(Move::new(sq(4), sq(6), flag::KING_CASTLE));
    }
    if pos.castling.has(queen_right)
        && !occ.contains(sq(3))
        && !occ.contains(sq(2))
        && !occ.contains(sq(1))
        && !attacked(sq(3))
        && !attacked(sq(2))
    {
        list.push(Move::new(sq(4), sq(2), flag::QUEEN_CASTLE));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(fen: &str) -> usize {
        Position::from_fen(fen).unwrap().legal_moves().len()
    }

    #[test]
    fn start_position_has_20_moves() {
        assert_eq!(Position::startpos().legal_moves().len(), 20);
    }

    #[test]
    fn kiwipete_has_48_moves() {
        assert_eq!(
            count("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            48
        );
    }

    #[test]
    fn checkmate_and_stalemate() {
        // Fool's mate: White is checkmated.
        let mate =
            Position::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
                .unwrap();
        assert!(mate.in_check());
        assert!(mate.legal_moves().is_empty());
        // Classic stalemate: Black to move, not in check, no moves.
        let stale = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(!stale.in_check());
        assert!(stale.legal_moves().is_empty());
    }

    #[test]
    fn pinned_pieces_cannot_leave_the_pin_line() {
        // The white knight on e2 is pinned by the rook on e8 against the king on e1.
        let pos = Position::from_fen("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap();
        let moves = pos.legal_moves();
        assert!(moves
            .iter()
            .all(|m| m.from() != "e2".parse::<Square>().unwrap()));
    }

    #[test]
    fn en_passant_that_exposes_the_king_is_illegal() {
        // White king a5, white pawn b5, black pawn c5 (just pushed), black rook h5: capturing
        // b5xc6 e.p. would remove both pawns from the fifth rank and expose the king.
        let pos = Position::from_fen("8/8/8/KPp4r/8/8/8/7k w - c6 0 1").unwrap();
        assert!(pos.ep_square.is_some());
        let moves = pos.legal_moves();
        assert!(moves.iter().all(|m| !m.is_en_passant()), "{moves:?}");
    }

    #[test]
    fn castling_rules() {
        // Both castles available.
        let both = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(
            both.legal_moves().iter().filter(|m| m.is_castle()).count(),
            2
        );
        // Black rook on f8 covers f1: no kingside castle, queenside still fine.
        let attacked = Position::from_fen("5r1k/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        let castles: Vec<_> = attacked
            .legal_moves()
            .iter()
            .filter(|m| m.is_castle())
            .copied()
            .collect();
        assert_eq!(castles.len(), 1);
        assert_eq!(castles[0].flags(), flag::QUEEN_CASTLE);
        // In check: no castling.
        let in_check = Position::from_fen("4r2k/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(in_check.legal_moves().iter().all(|m| !m.is_castle()));
        // Only the a1 rook's b1 square is attacked: queenside castling is still legal.
        let b1_attacked = Position::from_fen("1r5k/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
        assert!(b1_attacked.legal_moves().iter().any(|m| m.is_castle()));
    }

    #[test]
    fn promotions_generate_four_moves() {
        let pos = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let promos = pos
            .legal_moves()
            .iter()
            .filter(|m| m.is_promotion())
            .count();
        assert_eq!(promos, 4);
    }

    #[test]
    fn captures_are_a_subset_of_legal_moves() {
        for fen in crate::testpos::TEST_FENS {
            let pos = Position::from_fen(fen).unwrap();
            let legal = pos.legal_moves();
            let mut caps = MoveList::new();
            generate_captures(&pos, &mut caps);
            for &m in &caps {
                assert!(legal.contains(m), "{fen}: {m:?} is not legal");
                assert!(m.is_capture() || m.promotion_piece() == Some(PieceType::Queen));
            }
            for &m in &legal {
                if m.is_capture() && !m.is_promotion() {
                    assert!(caps.contains(m), "{fen}: capture {m:?} missing");
                }
            }
        }
    }
}
