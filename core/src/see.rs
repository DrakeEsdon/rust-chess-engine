//! Static exchange evaluation (SEE): does a capture sequence on one square win material?

use crate::attacks::{bishop_attacks, rook_attacks};
use crate::moves::Move;
use crate::position::Position;
use crate::types::{Bitboard, PieceType, Square};

/// Piece values used by SEE: pawn, knight, bishop, rook, queen, king.
pub const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 950, 20_000];

fn value(pt: PieceType) -> i32 {
    SEE_VALUES[pt.index()]
}

impl Position {
    /// True if the exchange that starts with `m` on its destination square gains at least
    /// `threshold` centipawns for the side making `m`, assuming both sides keep recapturing
    /// with their least valuable piece while it pays. Pins are ignored.
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        if m.is_castle() {
            return 0 >= threshold;
        }
        let from = m.from();
        let to = m.to();
        let mover = self
            .piece_at(from)
            .expect("a move starts on an occupied square");
        let us = mover.color;

        let mut occ = self.occupied ^ from.bb();
        let victim = if m.is_en_passant() {
            let sq = Square::new(to.file(), from.rank());
            occ ^= sq.bb();
            value(PieceType::Pawn)
        } else {
            self.piece_at(to).map_or(0, |p| value(p.piece_type))
        };
        // What stands on the square after our move (a promoted pawn is worth its new piece).
        let (gain_extra, on_square) = match m.promotion_piece() {
            Some(pt) => (value(pt) - value(PieceType::Pawn), value(pt)),
            None => (0, value(mover.piece_type)),
        };

        // If the exchange stopped right after our capture, would we reach the threshold?
        let mut swap = victim + gain_extra - threshold;
        if swap < 0 {
            return false;
        }
        // If the opponent recaptured and we stopped, would we still reach it?
        swap = on_square - swap;
        if swap <= 0 {
            return true;
        }

        let diagonal = self.pieces_of(us, PieceType::Bishop)
            | self.pieces_of(us.flip(), PieceType::Bishop)
            | self.pieces_of(us, PieceType::Queen)
            | self.pieces_of(us.flip(), PieceType::Queen);
        let straight = self.pieces_of(us, PieceType::Rook)
            | self.pieces_of(us.flip(), PieceType::Rook)
            | self.pieces_of(us, PieceType::Queen)
            | self.pieces_of(us.flip(), PieceType::Queen);

        let mut attackers = self.attackers_to(to, occ);
        let mut side = us;
        // `res` is true while the side that made the last capture is ahead of the threshold.
        let mut res = true;
        loop {
            side = side.flip();
            attackers &= occ;
            let mine = attackers & self.occupied_by[side.index()];
            if mine.is_empty() {
                break;
            }
            res = !res;
            let (pt, sq) = least_valuable(self, mine, side);
            if pt == PieceType::King {
                // The king may only recapture if the other side has no attacker left.
                if (attackers & self.occupied_by[side.flip().index()]).any() {
                    res = !res;
                }
                break;
            }
            swap = value(pt) - swap;
            if swap < i32::from(res) {
                break;
            }
            occ ^= sq.bb();
            // Sliders behind the piece that just captured join in (x-rays).
            if matches!(pt, PieceType::Pawn | PieceType::Bishop | PieceType::Queen) {
                attackers |= bishop_attacks(to, occ) & diagonal;
            }
            if matches!(pt, PieceType::Rook | PieceType::Queen) {
                attackers |= rook_attacks(to, occ) & straight;
            }
        }
        res
    }
}

fn least_valuable(
    pos: &Position,
    attackers: Bitboard,
    side: crate::types::Color,
) -> (PieceType, Square) {
    for pt in PieceType::ALL {
        let bb = attackers & pos.pieces_of(side, pt);
        if bb.any() {
            return (pt, bb.lsb());
        }
    }
    unreachable!("attackers is not empty")
}

#[cfg(test)]
mod tests {
    use crate::notation::parse_uci;
    use crate::position::Position;

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let pos = Position::from_fen(fen).unwrap();
        let m = parse_uci(&pos, uci).unwrap();
        pos.see_ge(m, threshold)
    }

    #[test]
    fn pawn_takes_an_undefended_knight() {
        let fen = "4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1";
        assert!(see(fen, "e4d5", 0));
        assert!(see(fen, "e4d5", 320));
        assert!(!see(fen, "e4d5", 400));
    }

    #[test]
    fn rook_takes_a_pawn_defended_by_a_pawn() {
        let fen = "4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1";
        assert!(!see(fen, "d1d5", 0));
        assert!(see(fen, "d1d5", -400));
    }

    #[test]
    fn xray_queen_behind_rook_wins_the_recapture() {
        // Rxd5 Rxd5 Qxd5: White wins a pawn and trades rooks.
        let with_queen = "3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1";
        assert!(see(with_queen, "d2d5", 0));
        assert!(see(with_queen, "d2d5", 100));
        assert!(!see(with_queen, "d2d5", 101));
        // Without the queen, Rxd5 Rxd5 loses the exchange.
        let without = "3rk3/8/8/3p4/8/8/3R4/4K3 w - - 0 1";
        assert!(!see(without, "d2d5", 0));
    }

    #[test]
    fn en_passant_counts_the_pawn() {
        let fen = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1";
        assert!(see(fen, "e5d6", 0));
        assert!(see(fen, "e5d6", 100));
        assert!(!see(fen, "e5d6", 101));
    }

    #[test]
    fn capture_promotion_counts_the_new_queen() {
        let fen = "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        // axb8=Q wins a rook and turns a pawn into a queen.
        assert!(see(fen, "a7b8q", 500 + 850));
        assert!(!see(fen, "a7b8q", 500 + 851));
    }

    #[test]
    fn king_cannot_recapture_a_defended_piece() {
        // Rxd5: the black king on d6 cannot take back because the queen x-rays d5.
        let defended = "8/8/3k4/3p4/8/8/3R4/3QK3 w - - 0 1";
        assert!(see(defended, "d2d5", 0));
        assert!(see(defended, "d2d5", 100));
        // Without the queen the king takes the rook.
        let undefended = "8/8/3k4/3p4/8/8/3R4/4K3 w - - 0 1";
        assert!(!see(undefended, "d2d5", 0));
    }

    #[test]
    fn quiet_moves_and_castling() {
        let pos = Position::startpos();
        let m = parse_uci(&pos, "e2e4").unwrap();
        assert!(pos.see_ge(m, 0));
        assert!(!pos.see_ge(m, 1));
        // A quiet move to a square attacked by a pawn loses the piece.
        let pawn_e5 = "4k3/8/8/4p3/8/8/8/2B1K3 w - - 0 1";
        assert!(!see(pawn_e5, "c1f4", 0));
        assert!(see(pawn_e5, "c1e3", 0)); // e3 is safe
        let castle = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        assert!(see(castle, "e1g1", 0));
    }
}
