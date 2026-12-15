//! Attack lookups for every piece type, plus `between`/`line` tables and attack queries on
//! a [`Position`].

use crate::magic::{slow_attacks, Slider, SliderTable};
use crate::position::Position;
use crate::rng::SplitMix64;
use crate::types::{Bitboard, Color, PieceType, Square};
use std::sync::OnceLock;

/// Fixed seed for the magic-number search, so the tables are the same on every run.
const MAGIC_SEED: u64 = 0x00C0_FFEE_0D15_EA5E;

pub(crate) struct Tables {
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    pawn: [[Bitboard; 64]; 2],
    rook: SliderTable,
    bishop: SliderTable,
    between: Vec<Bitboard>,
    line: Vec<Bitboard>,
}

fn leaper(sq: Square, offsets: &[(i8, i8)]) -> Bitboard {
    let mut bb = Bitboard::EMPTY;
    for &(df, dr) in offsets {
        let f = sq.file() as i8 + df;
        let r = sq.rank() as i8 + dr;
        if (0..8).contains(&f) && (0..8).contains(&r) {
            bb.set(Square::new(f as u8, r as u8));
        }
    }
    bb
}

pub(crate) fn build_tables() -> Tables {
    const KNIGHT: [(i8, i8); 8] = [
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ];
    const KING: [(i8, i8); 8] = [
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
    ];
    let mut knight = [Bitboard::EMPTY; 64];
    let mut king = [Bitboard::EMPTY; 64];
    let mut pawn = [[Bitboard::EMPTY; 64]; 2];
    for i in 0..64u8 {
        let sq = Square(i);
        knight[sq.index()] = leaper(sq, &KNIGHT);
        king[sq.index()] = leaper(sq, &KING);
        pawn[Color::White.index()][sq.index()] = leaper(sq, &[(-1, 1), (1, 1)]);
        pawn[Color::Black.index()][sq.index()] = leaper(sq, &[(-1, -1), (1, -1)]);
    }

    let mut rng = SplitMix64::new(MAGIC_SEED);
    let rook = SliderTable::new(Slider::Rook, &mut rng);
    let bishop = SliderTable::new(Slider::Bishop, &mut rng);

    // between/line use the slow reference on an empty board, so they do not depend on magics.
    let mut between = vec![Bitboard::EMPTY; 64 * 64];
    let mut line = vec![Bitboard::EMPTY; 64 * 64];
    for a in 0..64u8 {
        for b in 0..64u8 {
            if a == b {
                continue;
            }
            let (sa, sb) = (Square(a), Square(b));
            for kind in [Slider::Rook, Slider::Bishop] {
                let from_a = slow_attacks(kind, sa, Bitboard::EMPTY);
                if from_a.contains(sb) {
                    let from_b = slow_attacks(kind, sb, Bitboard::EMPTY);
                    let idx = a as usize * 64 + b as usize;
                    between[idx] =
                        slow_attacks(kind, sa, sb.bb()) & slow_attacks(kind, sb, sa.bb());
                    line[idx] = (from_a & from_b) | sa.bb() | sb.bb();
                }
            }
        }
    }

    Tables {
        knight,
        king,
        pawn,
        rook,
        bishop,
        between,
        line,
    }
}

pub(crate) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

/// Builds the lookup tables now instead of on first use (call once at program start).
pub fn init() {
    let _ = tables();
}

pub fn knight_attacks(sq: Square) -> Bitboard {
    tables().knight[sq.index()]
}

pub fn king_attacks(sq: Square) -> Bitboard {
    tables().king[sq.index()]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    tables().pawn[color.index()][sq.index()]
}

pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    tables().rook.lookup(sq, occ)
}

pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    tables().bishop.lookup(sq, occ)
}

pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

/// The squares strictly between `a` and `b` if they share a rank, file or diagonal, otherwise
/// empty.
pub fn between(a: Square, b: Square) -> Bitboard {
    tables().between[a.index() * 64 + b.index()]
}

/// The whole rank, file or diagonal through `a` and `b` (edge to edge, including both), or
/// empty if they are not aligned.
pub fn line(a: Square, b: Square) -> Bitboard {
    tables().line[a.index() * 64 + b.index()]
}

impl Position {
    /// Whether any piece of `by` attacks `sq` (given the current occupancy).
    pub fn is_square_attacked(&self, sq: Square, by: Color) -> bool {
        self.is_square_attacked_with(sq, by, self.occupied, Bitboard::EMPTY)
    }

    /// Like [`Position::is_square_attacked`] but with a hypothetical occupancy, ignoring the
    /// `by` pieces on the squares in `exclude` (captured pieces). Used to test whether a move
    /// would leave the mover's king in check without making the move.
    pub(crate) fn is_square_attacked_with(
        &self,
        sq: Square,
        by: Color,
        occ: Bitboard,
        exclude: Bitboard,
    ) -> bool {
        let their = |pt| self.pieces_of(by, pt) & !exclude;
        // A `by` pawn attacks `sq` exactly when a pawn of the other color on `sq` would attack
        // that pawn's square.
        if (pawn_attacks(by.flip(), sq) & their(PieceType::Pawn)).any() {
            return true;
        }
        if (knight_attacks(sq) & their(PieceType::Knight)).any() {
            return true;
        }
        if (king_attacks(sq) & their(PieceType::King)).any() {
            return true;
        }
        let diagonal = their(PieceType::Bishop) | their(PieceType::Queen);
        if (bishop_attacks(sq, occ) & diagonal).any() {
            return true;
        }
        let straight = their(PieceType::Rook) | their(PieceType::Queen);
        (rook_attacks(sq, occ) & straight).any()
    }

    /// Every piece (both colors) that attacks `sq` if only the pieces in `occ` are on the
    /// board. Pieces of this position that are not in `occ` are ignored.
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let p = |c: Color, pt: PieceType| self.pieces_of(c, pt);
        let pawns = (pawn_attacks(Color::Black, sq) & p(Color::White, PieceType::Pawn))
            | (pawn_attacks(Color::White, sq) & p(Color::Black, PieceType::Pawn));
        let knights = knight_attacks(sq)
            & (p(Color::White, PieceType::Knight) | p(Color::Black, PieceType::Knight));
        let kings = king_attacks(sq)
            & (p(Color::White, PieceType::King) | p(Color::Black, PieceType::King));
        let queens = p(Color::White, PieceType::Queen) | p(Color::Black, PieceType::Queen);
        let diagonal = bishop_attacks(sq, occ)
            & (queens | p(Color::White, PieceType::Bishop) | p(Color::Black, PieceType::Bishop));
        let straight = rook_attacks(sq, occ)
            & (queens | p(Color::White, PieceType::Rook) | p(Color::Black, PieceType::Rook));
        (pawns | knights | kings | diagonal | straight) & occ
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn sq(s: &str) -> Square {
        s.parse().unwrap()
    }

    #[test]
    fn magic_lookups_match_slow_reference() {
        let mut rng = SplitMix64::new(12345);
        for i in 0..64u8 {
            let s = Square(i);
            for _ in 0..1000 {
                // Densities from sparse to full, to exercise many occupancy patterns.
                let occ = Bitboard(match rng.below(3) {
                    0 => rng.next_u64(),
                    1 => rng.next_u64() & rng.next_u64(),
                    _ => rng.sparse_u64(),
                });
                assert_eq!(
                    rook_attacks(s, occ),
                    slow_attacks(Slider::Rook, s, occ),
                    "rook {s}"
                );
                assert_eq!(
                    bishop_attacks(s, occ),
                    slow_attacks(Slider::Bishop, s, occ),
                    "bishop {s}"
                );
            }
        }
    }

    #[test]
    fn leaper_squares() {
        let knight = knight_attacks(sq("a1"));
        assert_eq!(knight.count(), 2);
        assert!(knight.contains(sq("b3")) && knight.contains(sq("c2")));

        let king = king_attacks(sq("e1"));
        assert_eq!(king.count(), 5);
        for s in ["d1", "d2", "e2", "f2", "f1"] {
            assert!(king.contains(sq(s)), "{s}");
        }

        let pawn = pawn_attacks(Color::White, sq("e4"));
        assert_eq!(pawn.count(), 2);
        assert!(pawn.contains(sq("d5")) && pawn.contains(sq("f5")));
        let black = pawn_attacks(Color::Black, sq("e4"));
        assert!(black.contains(sq("d3")) && black.contains(sq("f3")));
        // Edge pawns attack one square; pawns on the last rank attack nothing.
        assert_eq!(pawn_attacks(Color::White, sq("a2")).count(), 1);
        assert!(pawn_attacks(Color::White, sq("e8")).is_empty());
        assert!(pawn_attacks(Color::Black, sq("e1")).is_empty());
    }

    #[test]
    fn attacked_squares_in_the_start_position() {
        let pos = Position::startpos();
        assert!(pos.is_square_attacked(sq("f3"), Color::White));
        assert!(!pos.is_square_attacked(sq("f3"), Color::Black));
        assert!(pos.is_square_attacked(sq("f6"), Color::Black));
        assert!(!pos.is_square_attacked(sq("f6"), Color::White));
        // e4 is not attacked by anyone yet.
        assert!(!pos.is_square_attacked(sq("e4"), Color::White));
        assert!(!pos.is_square_attacked(sq("e4"), Color::Black));
        // A piece defends its neighbours: the knight on g1 covers e2 and f3.
        assert!(pos.is_square_attacked(sq("e2"), Color::White));
    }

    #[test]
    fn attackers_to_counts_all_attackers() {
        // Two white pieces and one black piece attack the black pawn on d5.
        let pos = Position::from_fen("3q2k1/8/8/3p4/8/2N5/8/3RK3 w - - 0 1").unwrap();
        let attackers = pos.attackers_to(sq("d5"), pos.occupied);
        // White: knight c3, rook d1. Black: queen d8.
        assert_eq!(attackers.count(), 3);
        assert!(attackers.contains(sq("c3")));
        assert!(attackers.contains(sq("d1")));
        assert!(attackers.contains(sq("d8")));
        // Without the pawn's own square blocking nothing changes, but removing the rook from
        // the occupancy removes it from the attackers.
        let occ = pos.occupied & !sq("d1").bb();
        assert!(!pos.attackers_to(sq("d5"), occ).contains(sq("d1")));
    }

    #[test]
    fn between_and_line() {
        assert_eq!(between(sq("a1"), sq("a4")).count(), 2);
        assert!(between(sq("a1"), sq("a4")).contains(sq("a2")));
        assert_eq!(between(sq("a1"), sq("h8")).count(), 6);
        assert!(between(sq("a1"), sq("b3")).is_empty());
        assert!(between(sq("a1"), sq("b1")).is_empty());
        assert_eq!(line(sq("c3"), sq("e5")).count(), 8); // the whole a1-h8 diagonal
        assert_eq!(line(sq("a1"), sq("h1")).count(), 8);
        assert!(line(sq("a1"), sq("b3")).is_empty());
        // Symmetric.
        assert_eq!(between(sq("h1"), sq("a8")), between(sq("a8"), sq("h1")));
    }

    #[test]
    fn table_build_time() {
        let start = Instant::now();
        let t = build_tables();
        let elapsed = start.elapsed();
        eprintln!("attack table initialisation took {elapsed:?}");
        assert_eq!(t.knight[0].count(), 2);
        assert!(elapsed.as_secs() < 10, "table build too slow: {elapsed:?}");
    }
}
