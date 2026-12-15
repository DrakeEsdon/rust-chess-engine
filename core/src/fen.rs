//! FEN parsing and printing.

use crate::position::Position;
use crate::types::{CastlingRights, Color, Piece, PieceType, Square};
use std::fmt;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    FieldCount(usize),
    RankCount(usize),
    BadPieceChar(char),
    BadRankLength(usize),
    BadSideToMove(String),
    BadCastling(String),
    BadEnPassant(String),
    BadNumber(String),
    KingCount { color: Color, count: u32 },
    PawnOnBackRank,
    CastlingWithoutRookOrKing,
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FenError::FieldCount(n) => write!(f, "expected 4 to 6 FEN fields, found {n}"),
            FenError::RankCount(n) => write!(f, "expected 8 ranks, found {n}"),
            FenError::BadPieceChar(c) => write!(f, "unknown piece letter '{c}'"),
            FenError::BadRankLength(r) => write!(f, "rank {} does not have 8 squares", 8 - r),
            FenError::BadSideToMove(s) => write!(f, "bad side to move '{s}'"),
            FenError::BadCastling(s) => write!(f, "bad castling field '{s}'"),
            FenError::BadEnPassant(s) => write!(f, "bad en-passant field '{s}'"),
            FenError::BadNumber(s) => write!(f, "bad move counter '{s}'"),
            FenError::KingCount { color, count } => {
                write!(f, "{color:?} has {count} kings, expected exactly 1")
            }
            FenError::PawnOnBackRank => write!(f, "pawn on the first or last rank"),
            FenError::CastlingWithoutRookOrKing => {
                write!(
                    f,
                    "castling right without the king and rook on their squares"
                )
            }
        }
    }
}

impl std::error::Error for FenError {}

impl Position {
    /// The standard starting position.
    pub fn startpos() -> Position {
        Position::from_fen(START_FEN).expect("START_FEN is valid")
    }

    /// Parses a FEN. The two move counters are optional (some position databases
    /// omits them); they default to 0 and 1.
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&fields.len()) {
            return Err(FenError::FieldCount(fields.len()));
        }

        let mut pos = Position::empty();

        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(FenError::RankCount(ranks.len()));
        }
        for (i, rank_text) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u32;
            for c in rank_text.chars() {
                if let Some(d) = c.to_digit(10) {
                    if d == 0 || d > 8 {
                        return Err(FenError::BadRankLength(i));
                    }
                    file += d;
                } else {
                    let piece = Piece::from_char(c).ok_or(FenError::BadPieceChar(c))?;
                    if file >= 8 {
                        return Err(FenError::BadRankLength(i));
                    }
                    pos.put_piece(Square::new(file as u8, rank), piece);
                    file += 1;
                }
                if file > 8 {
                    return Err(FenError::BadRankLength(i));
                }
            }
            if file != 8 {
                return Err(FenError::BadRankLength(i));
            }
        }

        pos.side_to_move = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(FenError::BadSideToMove(other.to_string())),
        };

        let mut rights = 0u8;
        if fields[2] != "-" {
            for c in fields[2].chars() {
                let flag = match c {
                    'K' => CastlingRights::WK,
                    'Q' => CastlingRights::WQ,
                    'k' => CastlingRights::BK,
                    'q' => CastlingRights::BQ,
                    _ => return Err(FenError::BadCastling(fields[2].to_string())),
                };
                if rights & flag != 0 {
                    return Err(FenError::BadCastling(fields[2].to_string()));
                }
                rights |= flag;
            }
        }
        pos.castling = CastlingRights(rights);

        let ep_candidate = if fields[3] == "-" {
            None
        } else {
            let sq: Square = fields[3]
                .parse()
                .map_err(|_| FenError::BadEnPassant(fields[3].to_string()))?;
            let expected_rank = match pos.side_to_move {
                Color::White => 5,
                Color::Black => 2,
            };
            if sq.rank() != expected_rank {
                return Err(FenError::BadEnPassant(fields[3].to_string()));
            }
            Some(sq)
        };

        pos.halfmove_clock = match fields.get(4) {
            Some(s) => s.parse().map_err(|_| FenError::BadNumber(s.to_string()))?,
            None => 0,
        };
        pos.fullmove_number = match fields.get(5) {
            Some(s) => s.parse().map_err(|_| FenError::BadNumber(s.to_string()))?,
            None => 1,
        };

        pos.validate()?;

        // Record the en-passant square only if a capture is really possible.
        pos.ep_square = ep_candidate.filter(|&ep| pos.ep_capture_possible(ep, pos.side_to_move));

        pos.hash = pos.compute_hash_from_scratch();
        Ok(pos)
    }

    fn validate(&self) -> Result<(), FenError> {
        for color in Color::ALL {
            let count = self.pieces_of(color, PieceType::King).count();
            if count != 1 {
                return Err(FenError::KingCount { color, count });
            }
        }
        let back_ranks = crate::types::Bitboard::RANK_1 | crate::types::Bitboard::RANK_8;
        let all_pawns = self.pieces_of(Color::White, PieceType::Pawn)
            | self.pieces_of(Color::Black, PieceType::Pawn);
        if (all_pawns & back_ranks).any() {
            return Err(FenError::PawnOnBackRank);
        }

        let has = |color: Color, pt: PieceType, sq: &str| {
            let sq: Square = sq.parse().expect("constant square");
            self.piece_at(sq) == Some(Piece::new(color, pt))
        };
        let needs = [
            (CastlingRights::WK, Color::White, "e1", "h1"),
            (CastlingRights::WQ, Color::White, "e1", "a1"),
            (CastlingRights::BK, Color::Black, "e8", "h8"),
            (CastlingRights::BQ, Color::Black, "e8", "a8"),
        ];
        for (flag, color, king_sq, rook_sq) in needs {
            if self.castling.has(flag)
                && !(has(color, PieceType::King, king_sq) && has(color, PieceType::Rook, rook_sq))
            {
                return Err(FenError::CastlingWithoutRookOrKing);
            }
        }
        Ok(())
    }

    /// The position as a six-field FEN.
    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8u8).rev() {
            let mut empty = 0;
            for file in 0..8u8 {
                match self.piece_at(Square::new(file, rank)) {
                    Some(p) => {
                        if empty > 0 {
                            out.push_str(&empty.to_string());
                            empty = 0;
                        }
                        out.push(p.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if self.side_to_move == Color::White {
            'w'
        } else {
            'b'
        });
        out.push(' ');
        if self.castling.is_empty() {
            out.push('-');
        } else {
            for (flag, c) in [
                (CastlingRights::WK, 'K'),
                (CastlingRights::WQ, 'Q'),
                (CastlingRights::BK, 'k'),
                (CastlingRights::BQ, 'q'),
            ] {
                if self.castling.has(flag) {
                    out.push(c);
                }
            }
        }
        out.push(' ');
        match self.ep_square {
            Some(sq) => out.push_str(&sq.to_string()),
            None => out.push('-'),
        }
        out.push_str(&format!(
            " {} {}",
            self.halfmove_clock, self.fullmove_number
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpos::TEST_FENS;

    #[test]
    fn round_trip_all_test_positions() {
        for fen in TEST_FENS {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(pos.to_fen(), fen);
            assert_eq!(pos.hash, pos.compute_hash_from_scratch(), "{fen}");
        }
    }

    #[test]
    fn startpos_matches_constant() {
        assert_eq!(Position::startpos().to_fen(), START_FEN);
        assert_eq!(Position::startpos().occupied.count(), 32);
    }

    #[test]
    fn four_field_fen_gets_default_counters() {
        let pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -").unwrap();
        assert_eq!(pos.halfmove_clock, 0);
        assert_eq!(pos.fullmove_number, 1);
        assert!(pos.to_fen().ends_with(" 0 1"));
    }

    #[test]
    fn invalid_fens_are_errors() {
        let bad = [
            "",
            "8/8/8/8/8/8/8/8 w - - 0 1",       // no kings
            "4k3/8/8/8/8/8/8/4K3/8 w - - 0 1", // nine ranks
            "4k3/8/8/8/8/8/8/4X3 w - - 0 1",   // bad piece
            "4k3/8/8/8/8/8/8/4K2 w - - 0 1",   // short rank
            "4k3/8/8/8/8/8/8/4K3 x - - 0 1",   // bad side
            "4k3/8/8/8/8/8/8/4K3 w Z - 0 1",   // bad castling
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1",   // right without rook
            "4k3/8/8/8/8/8/8/4K3 w - e4 0 1",  // ep on wrong rank
            "4k3/8/8/8/8/8/8/4K3 w - - x 1",   // bad counter
            "4k2P/8/8/8/8/8/8/4K3 w - - 0 1",  // pawn on back rank
            "4k3/8/8/8/8/8/8/4KK2 w - - 0 1",  // two white kings
            "4k3/8/8/8/8/8/8/4K3 w",           // too few fields
        ];
        for fen in bad {
            assert!(Position::from_fen(fen).is_err(), "should reject: {fen:?}");
        }
    }

    #[test]
    fn en_passant_square_kept_only_when_capturable() {
        // White pawn on e5 next to the just-pushed d7-d5: capture possible.
        let p = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        assert_eq!(p.ep_square, Some("d6".parse().unwrap()));
        assert!(p.to_fen().contains(" d6 "));
        // No white pawn nearby: the square is dropped, so the hash matches the same position
        // written without it.
        let q = Position::from_fen("4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1").unwrap();
        let r = Position::from_fen("4k3/8/8/3p4/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(q.ep_square, None);
        assert_eq!(q.hash, r.hash);
    }

    #[test]
    fn hash_depends_on_side_castling_and_pieces() {
        let a = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let b = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").unwrap();
        let c = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1").unwrap();
        assert_ne!(a.hash, b.hash);
        assert_ne!(a.hash, c.hash);
    }
}
