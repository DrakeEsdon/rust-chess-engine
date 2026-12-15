//! Basic chess types: colors, pieces, squares, bitboards, castling rights.

use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, Shr};
use std::str::FromStr;

/// The two sides.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];

    /// The other side.
    pub fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// The six kinds of piece.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    /// Inverse of [`PieceType::index`]. Panics if `i >= 6`.
    pub fn from_index(i: usize) -> PieceType {
        PieceType::ALL[i]
    }
}

/// A colored piece.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub struct Piece {
    pub color: Color,
    pub piece_type: PieceType,
}

impl Piece {
    pub fn new(color: Color, piece_type: PieceType) -> Piece {
        Piece { color, piece_type }
    }

    /// Index in `0..12`: `color * 6 + piece_type`.
    pub fn index(self) -> usize {
        self.color.index() * 6 + self.piece_type.index()
    }

    /// Inverse of [`Piece::index`]. Panics if `i >= 12`.
    pub fn from_index(i: usize) -> Piece {
        Piece::new(Color::ALL[i / 6], PieceType::from_index(i % 6))
    }

    /// FEN letter: uppercase for White, lowercase for Black.
    pub fn to_char(self) -> char {
        let c = match self.piece_type {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        };
        match self.color {
            Color::White => c.to_ascii_uppercase(),
            Color::Black => c,
        }
    }

    pub fn from_char(c: char) -> Option<Piece> {
        let piece_type = match c.to_ascii_lowercase() {
            'p' => PieceType::Pawn,
            'n' => PieceType::Knight,
            'b' => PieceType::Bishop,
            'r' => PieceType::Rook,
            'q' => PieceType::Queen,
            'k' => PieceType::King,
            _ => return None,
        };
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        Some(Piece::new(color, piece_type))
    }
}

/// A square, numbered a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Square(pub u8);

impl Square {
    /// `file` and `rank` are both `0..8` (a = 0, rank 1 = 0).
    pub fn new(file: u8, rank: u8) -> Square {
        debug_assert!(file < 8 && rank < 8);
        Square(rank * 8 + file)
    }

    pub fn file(self) -> u8 {
        self.0 & 7
    }

    pub fn rank(self) -> u8 {
        self.0 >> 3
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// The single-bit bitboard for this square.
    pub fn bb(self) -> Bitboard {
        Bitboard(1u64 << self.0)
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}",
            (b'a' + self.file()) as char,
            (b'1' + self.rank()) as char
        )
    }
}

/// Error returned when text is not a square such as `e4`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseSquareError;

impl fmt::Display for ParseSquareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not a valid square")
    }
}

impl std::error::Error for ParseSquareError {}

impl FromStr for Square {
    type Err = ParseSquareError;

    fn from_str(s: &str) -> Result<Square, ParseSquareError> {
        let b = s.as_bytes();
        if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
            return Err(ParseSquareError);
        }
        Ok(Square::new(b[0] - b'a', b[1] - b'1'))
    }
}

/// A set of squares, one bit per square (bit `n` is square `n`).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash, Default)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);
    pub const FULL: Bitboard = Bitboard(!0);

    pub const FILE_A: Bitboard = Bitboard(0x0101_0101_0101_0101);
    pub const FILE_B: Bitboard = Bitboard(0x0202_0202_0202_0202);
    pub const FILE_G: Bitboard = Bitboard(0x4040_4040_4040_4040);
    pub const FILE_H: Bitboard = Bitboard(0x8080_8080_8080_8080);
    pub const RANK_1: Bitboard = Bitboard(0x0000_0000_0000_00FF);
    pub const RANK_2: Bitboard = Bitboard(0x0000_0000_0000_FF00);
    pub const RANK_3: Bitboard = Bitboard(0x0000_0000_00FF_0000);
    pub const RANK_4: Bitboard = Bitboard(0x0000_0000_FF00_0000);
    pub const RANK_5: Bitboard = Bitboard(0x0000_00FF_0000_0000);
    pub const RANK_6: Bitboard = Bitboard(0x0000_FF00_0000_0000);
    pub const RANK_7: Bitboard = Bitboard(0x00FF_0000_0000_0000);
    pub const RANK_8: Bitboard = Bitboard(0xFF00_0000_0000_0000);

    /// The file mask for file `f` (`0..8`).
    pub fn file_mask(f: u8) -> Bitboard {
        Bitboard(0x0101_0101_0101_0101u64 << f)
    }

    /// The rank mask for rank `r` (`0..8`).
    pub fn rank_mask(r: u8) -> Bitboard {
        Bitboard(0xFFu64 << (8 * r))
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn any(self) -> bool {
        self.0 != 0
    }

    /// Number of squares in the set.
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    pub fn contains(self, sq: Square) -> bool {
        self.0 & (1u64 << sq.0) != 0
    }

    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u64 << sq.0;
    }

    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u64 << sq.0);
    }

    /// The lowest-numbered square in the set. The set must not be empty.
    pub fn lsb(self) -> Square {
        debug_assert!(self.0 != 0);
        Square(self.0.trailing_zeros() as u8)
    }

    /// Removes and returns the lowest-numbered square. The set must not be empty.
    pub fn pop_lsb(&mut self) -> Square {
        let sq = self.lsb();
        self.0 &= self.0 - 1;
        sq
    }
}

impl Iterator for Bitboard {
    type Item = Square;

    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(self.pop_lsb())
        }
    }
}

macro_rules! bit_op {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident, $op:tt) => {
        impl $trait for Bitboard {
            type Output = Bitboard;
            fn $method(self, rhs: Bitboard) -> Bitboard {
                Bitboard(self.0 $op rhs.0)
            }
        }
        impl $assign_trait for Bitboard {
            fn $assign_method(&mut self, rhs: Bitboard) {
                self.0 = self.0 $op rhs.0;
            }
        }
    };
}

bit_op!(BitAnd, bitand, BitAndAssign, bitand_assign, &);
bit_op!(BitOr, bitor, BitOrAssign, bitor_assign, |);
bit_op!(BitXor, bitxor, BitXorAssign, bitxor_assign, ^);

impl Not for Bitboard {
    type Output = Bitboard;
    fn not(self) -> Bitboard {
        Bitboard(!self.0)
    }
}

impl Shl<u32> for Bitboard {
    type Output = Bitboard;
    fn shl(self, rhs: u32) -> Bitboard {
        Bitboard(self.0 << rhs)
    }
}

impl Shr<u32> for Bitboard {
    type Output = Bitboard;
    fn shr(self, rhs: u32) -> Bitboard {
        Bitboard(self.0 >> rhs)
    }
}

/// Which castling moves are still allowed, as four bits.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash, Default)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const WK: u8 = 1;
    pub const WQ: u8 = 2;
    pub const BK: u8 = 4;
    pub const BQ: u8 = 8;
    pub const ALL: CastlingRights = CastlingRights(15);
    pub const NONE: CastlingRights = CastlingRights(0);

    pub fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }

    /// Removes every right whose bit is set in `mask`.
    pub fn remove(&mut self, mask: u8) {
        self.0 &= !mask;
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_layout() {
        assert_eq!(Square::new(0, 0), Square(0));
        assert_eq!(Square::new(7, 7), Square(63));
        let e4: Square = "e4".parse().unwrap();
        assert_eq!(e4.file(), 4);
        assert_eq!(e4.rank(), 3);
        assert_eq!(e4.to_string(), "e4");
        assert_eq!("a1".parse::<Square>().unwrap(), Square(0));
        assert_eq!("h8".parse::<Square>().unwrap(), Square(63));
    }

    #[test]
    fn square_parse_rejects_garbage() {
        for bad in ["", "e", "e9", "i4", "e44", "E4", "4e"] {
            assert!(bad.parse::<Square>().is_err(), "{bad} should fail");
        }
    }

    #[test]
    fn piece_char_round_trip() {
        for i in 0..12 {
            let p = Piece::from_index(i);
            assert_eq!(p.index(), i);
            assert_eq!(Piece::from_char(p.to_char()), Some(p));
        }
        assert_eq!(Piece::from_char('x'), None);
        assert_eq!(
            Piece::from_char('N'),
            Some(Piece::new(Color::White, PieceType::Knight))
        );
    }

    #[test]
    fn bitboard_basics() {
        let mut bb = Bitboard::EMPTY;
        bb.set(Square(0));
        bb.set(Square(63));
        bb.set(Square(27));
        assert_eq!(bb.count(), 3);
        assert!(bb.contains(Square(27)));
        assert_eq!(bb.lsb(), Square(0));
        let squares: Vec<Square> = bb.collect();
        assert_eq!(squares, vec![Square(0), Square(27), Square(63)]);
        bb.clear(Square(27));
        assert!(!bb.contains(Square(27)));
        let mut copy = bb;
        assert_eq!(copy.pop_lsb(), Square(0));
        assert_eq!(copy.count(), 1);
    }

    #[test]
    fn masks() {
        assert_eq!(Bitboard::file_mask(0), Bitboard::FILE_A);
        assert_eq!(Bitboard::file_mask(7), Bitboard::FILE_H);
        assert_eq!(Bitboard::rank_mask(0), Bitboard::RANK_1);
        assert_eq!(Bitboard::rank_mask(7), Bitboard::RANK_8);
        assert_eq!(Bitboard::rank_mask(3), Bitboard::RANK_4);
        assert_eq!(Bitboard::FILE_A.count(), 8);
    }

    #[test]
    fn castling_rights_ops() {
        let mut c = CastlingRights::ALL;
        assert!(c.has(CastlingRights::WK) && c.has(CastlingRights::BQ));
        c.remove(CastlingRights::WK | CastlingRights::WQ);
        assert!(!c.has(CastlingRights::WK));
        assert!(c.has(CastlingRights::BK));
        assert_eq!(c.0, 12);
    }
}
