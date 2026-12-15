//! Move encoding and a fixed-size move list.

use crate::types::{PieceType, Square};
use std::fmt;

/// Move flags (the top 4 bits of a [`Move`]).
pub mod flag {
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EP_CAPTURE: u16 = 5;
    pub const PROMO_KNIGHT: u16 = 8;
    pub const PROMO_BISHOP: u16 = 9;
    pub const PROMO_ROOK: u16 = 10;
    pub const PROMO_QUEEN: u16 = 11;
    pub const PROMO_CAPTURE_KNIGHT: u16 = 12;
    pub const PROMO_CAPTURE_BISHOP: u16 = 13;
    pub const PROMO_CAPTURE_ROOK: u16 = 14;
    pub const PROMO_CAPTURE_QUEEN: u16 = 15;
}

/// A move packed into 16 bits: from (6 bits), to (6 bits), flags (4 bits).
///
/// Castling is stored as the king's move (`e1g1`, `e1c1`, `e8g8`, `e8c8`).
/// Bit 2 of the flags is set for every capture (including en passant), bit 3 for promotions.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct Move(pub u16);

impl Move {
    /// A placeholder that is never a legal move (a1 to a1).
    pub const NULL: Move = Move(0);

    pub fn new(from: Square, to: Square, flags: u16) -> Move {
        Move(u16::from(from.0) | (u16::from(to.0) << 6) | (flags << 12))
    }

    pub fn from(self) -> Square {
        Square((self.0 & 63) as u8)
    }

    pub fn to(self) -> Square {
        Square(((self.0 >> 6) & 63) as u8)
    }

    pub fn flags(self) -> u16 {
        self.0 >> 12
    }

    pub fn is_null(self) -> bool {
        self.0 == 0
    }

    pub fn is_capture(self) -> bool {
        self.flags() & 4 != 0
    }

    pub fn is_promotion(self) -> bool {
        self.flags() & 8 != 0
    }

    pub fn is_en_passant(self) -> bool {
        self.flags() == flag::EP_CAPTURE
    }

    pub fn is_double_push(self) -> bool {
        self.flags() == flag::DOUBLE_PUSH
    }

    pub fn is_castle(self) -> bool {
        matches!(self.flags(), flag::KING_CASTLE | flag::QUEEN_CASTLE)
    }

    /// The piece a pawn promotes to, for promotion moves.
    pub fn promotion_piece(self) -> Option<PieceType> {
        if !self.is_promotion() {
            return None;
        }
        Some(match self.flags() & 3 {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => PieceType::Queen,
        })
    }
}

impl fmt::Display for Move {
    /// Coordinate text such as `e2e4` or `e7e8q`. (Standard UCI parsing and printing with
    /// castling variants lives in the `notation` module.)
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_null() {
            return write!(f, "0000");
        }
        write!(f, "{}{}", self.from(), self.to())?;
        if let Some(pt) = self.promotion_piece() {
            let c = match pt {
                PieceType::Knight => 'n',
                PieceType::Bishop => 'b',
                PieceType::Rook => 'r',
                _ => 'q',
            };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The most moves any chess position can have is 218; 256 leaves headroom.
pub const MAX_MOVES: usize = 256;

/// A fixed-capacity list of moves (no heap allocation).
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }

    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = m;
        self.len += 1;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }

    pub fn contains(&self, m: Move) -> bool {
        self.as_slice().contains(&m)
    }
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}

impl std::ops::Index<usize> for MoveList {
    type Output = Move;
    fn index(&self, i: usize) -> &Move {
        &self.as_slice()[i]
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(s: &str) -> Square {
        s.parse().unwrap()
    }

    #[test]
    fn pack_and_unpack() {
        let m = Move::new(sq("e7"), sq("e8"), flag::PROMO_CAPTURE_QUEEN);
        assert_eq!(m.from(), sq("e7"));
        assert_eq!(m.to(), sq("e8"));
        assert!(m.is_capture() && m.is_promotion());
        assert_eq!(m.promotion_piece(), Some(PieceType::Queen));
        assert_eq!(m.to_string(), "e7e8q");
        assert_eq!(format!("{m:?}"), "e7e8q");
    }

    #[test]
    fn flag_predicates() {
        let quiet = Move::new(sq("e2"), sq("e3"), flag::QUIET);
        assert!(!quiet.is_capture() && !quiet.is_promotion() && !quiet.is_castle());
        let dbl = Move::new(sq("e2"), sq("e4"), flag::DOUBLE_PUSH);
        assert!(dbl.is_double_push() && !dbl.is_capture());
        let ep = Move::new(sq("e5"), sq("d6"), flag::EP_CAPTURE);
        assert!(ep.is_en_passant() && ep.is_capture());
        let castle = Move::new(sq("e1"), sq("g1"), flag::KING_CASTLE);
        assert!(castle.is_castle() && !castle.is_capture());
        let promo = Move::new(sq("a7"), sq("a8"), flag::PROMO_KNIGHT);
        assert!(promo.is_promotion() && !promo.is_capture());
        assert_eq!(promo.promotion_piece(), Some(PieceType::Knight));
        assert_eq!(quiet.promotion_piece(), None);
    }

    #[test]
    fn null_move() {
        assert!(Move::NULL.is_null());
        assert_eq!(Move::NULL.to_string(), "0000");
        assert!(!Move::new(sq("a1"), sq("a2"), flag::QUIET).is_null());
    }

    #[test]
    fn move_list_basics() {
        let mut list = MoveList::new();
        assert!(list.is_empty());
        let m = Move::new(sq("g1"), sq("f3"), flag::QUIET);
        list.push(m);
        assert_eq!(list.len(), 1);
        assert!(list.contains(m));
        assert_eq!(list[0], m);
        list.clear();
        assert!(list.is_empty());
    }
}
