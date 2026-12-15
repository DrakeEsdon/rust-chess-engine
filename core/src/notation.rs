//! Move notation: UCI coordinate moves (`e2e4`, `e7e8q`) and SAN (`Nf3`, `exd5`, `O-O`,
//! `e8=Q+`), in both directions.

use crate::moves::Move;
use crate::position::Position;
use crate::types::{PieceType, Square};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotationError {
    /// The text is not shaped like a move.
    BadFormat(String),
    /// Well-formed, but not a legal move in this position.
    Illegal(String),
    /// SAN that matches more than one legal move.
    Ambiguous(String),
}

impl fmt::Display for NotationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotationError::BadFormat(s) => write!(f, "'{s}' is not a move"),
            NotationError::Illegal(s) => write!(f, "'{s}' is not legal here"),
            NotationError::Ambiguous(s) => write!(f, "'{s}' is ambiguous"),
        }
    }
}

impl std::error::Error for NotationError {}

fn piece_letter(pt: PieceType) -> char {
    match pt {
        PieceType::Pawn => 'P',
        PieceType::Knight => 'N',
        PieceType::Bishop => 'B',
        PieceType::Rook => 'R',
        PieceType::Queen => 'Q',
        PieceType::King => 'K',
    }
}

fn promotion_from_letter(c: char) -> Option<PieceType> {
    match c.to_ascii_lowercase() {
        'n' => Some(PieceType::Knight),
        'b' => Some(PieceType::Bishop),
        'r' => Some(PieceType::Rook),
        'q' => Some(PieceType::Queen),
        _ => None,
    }
}

/// UCI text for a move: `e2e4`, `e7e8q`; castling is the king's move (`e1g1`).
pub fn move_to_uci(m: Move) -> String {
    m.to_string()
}

/// Parses a UCI move and checks it against the legal moves of `pos`.
///
/// Castling is accepted both as the king's two-square move (`e1g1`) and as "king takes own
/// rook" (`e1h1`, the Chess960 style used by some databases).
pub fn parse_uci(pos: &Position, text: &str) -> Result<Move, NotationError> {
    let bad = || NotationError::BadFormat(text.to_string());
    if !text.is_ascii() || !(4..=5).contains(&text.len()) {
        return Err(bad());
    }
    let from: Square = text[0..2].parse().map_err(|_| bad())?;
    let to: Square = text[2..4].parse().map_err(|_| bad())?;
    let promotion = match text.len() {
        5 => Some(promotion_from_letter(text.as_bytes()[4] as char).ok_or_else(bad)?),
        _ => None,
    };
    let legal = pos.legal_moves();
    if let Some(&m) = legal
        .iter()
        .find(|m| m.from() == from && m.to() == to && m.promotion_piece() == promotion)
    {
        return Ok(m);
    }
    // King takes own rook: map onto the matching castling move.
    if promotion.is_none() {
        let king = pos.piece_at(from);
        let rook = pos.piece_at(to);
        if let (Some(k), Some(r)) = (king, rook) {
            if k.piece_type == PieceType::King
                && r.piece_type == PieceType::Rook
                && k.color == r.color
                && from.rank() == to.rank()
            {
                let king_to_file = if to.file() > from.file() { 6 } else { 2 };
                let target = Square::new(king_to_file, from.rank());
                if let Some(&m) = legal
                    .iter()
                    .find(|m| m.is_castle() && m.from() == from && m.to() == target)
                {
                    return Ok(m);
                }
            }
        }
    }
    Err(NotationError::Illegal(text.to_string()))
}

/// Standard algebraic notation for a legal move of `pos`, including `+` / `#`.
pub fn move_to_san(pos: &Position, m: Move) -> String {
    let mut out = String::new();
    if m.is_castle() {
        out.push_str(if m.to().file() == 6 { "O-O" } else { "O-O-O" });
    } else {
        let piece = pos
            .piece_at(m.from())
            .expect("move must start on an occupied square")
            .piece_type;
        if piece == PieceType::Pawn {
            if m.is_capture() {
                out.push((b'a' + m.from().file()) as char);
            }
        } else {
            out.push(piece_letter(piece));
            // Disambiguate against other legal moves of the same piece type to the same square.
            let rivals: Vec<Move> = pos
                .legal_moves()
                .iter()
                .copied()
                .filter(|o| {
                    o.to() == m.to()
                        && o.from() != m.from()
                        && pos.piece_at(o.from()).map(|p| p.piece_type) == Some(piece)
                })
                .collect();
            if !rivals.is_empty() {
                let same_file = rivals.iter().any(|o| o.from().file() == m.from().file());
                let same_rank = rivals.iter().any(|o| o.from().rank() == m.from().rank());
                if !same_file {
                    out.push((b'a' + m.from().file()) as char);
                } else if !same_rank {
                    out.push((b'1' + m.from().rank()) as char);
                } else {
                    out.push_str(&m.from().to_string());
                }
            }
        }
        if m.is_capture() {
            out.push('x');
        }
        out.push_str(&m.to().to_string());
        if let Some(pt) = m.promotion_piece() {
            out.push('=');
            out.push(piece_letter(pt));
        }
    }
    let mut after = pos.clone();
    after.make_move(m);
    if after.in_check() {
        out.push(if after.legal_moves().is_empty() {
            '#'
        } else {
            '+'
        });
    }
    out
}

/// Parses SAN against the legal moves of `pos`. Tolerates trailing `+ # ! ?` and `0-0`.
pub fn parse_san(pos: &Position, text: &str) -> Result<Move, NotationError> {
    let bad = || NotationError::BadFormat(text.to_string());
    let s = text.trim().trim_end_matches(['+', '#', '!', '?']);
    if s.is_empty() || !s.is_ascii() {
        return Err(bad());
    }
    let legal = pos.legal_moves();

    // Castling.
    let castle_kind = match s {
        "O-O" | "0-0" => Some(6),
        "O-O-O" | "0-0-0" => Some(2),
        _ => None,
    };
    if let Some(king_to_file) = castle_kind {
        return legal
            .iter()
            .find(|m| m.is_castle() && m.to().file() == king_to_file)
            .copied()
            .ok_or_else(|| NotationError::Illegal(text.to_string()));
    }

    let mut rest = s;
    let piece = match rest.chars().next() {
        Some(c @ ('N' | 'B' | 'R' | 'Q' | 'K')) => {
            rest = &rest[1..];
            match c {
                'N' => PieceType::Knight,
                'B' => PieceType::Bishop,
                'R' => PieceType::Rook,
                'Q' => PieceType::Queen,
                _ => PieceType::King,
            }
        }
        _ => PieceType::Pawn,
    };

    // Promotion suffix: `=Q`, or a bare trailing letter on a pawn move (`e8Q`).
    let mut promotion = None;
    if let Some((head, tail)) = rest.split_once('=') {
        let mut chars = tail.chars();
        let letter = chars.next().ok_or_else(bad)?;
        if chars.next().is_some() {
            return Err(bad());
        }
        promotion = Some(promotion_from_letter(letter).ok_or_else(bad)?);
        rest = head;
    } else if piece == PieceType::Pawn && rest.len() >= 3 {
        if let Some(last) = rest.chars().last().filter(|c| c.is_ascii_uppercase()) {
            promotion = Some(promotion_from_letter(last).ok_or_else(bad)?);
            rest = &rest[..rest.len() - 1];
        }
    }

    let has_capture_mark = rest.contains('x');
    let cleaned: String = rest.chars().filter(|&c| c != 'x').collect();
    if cleaned.len() < 2 {
        return Err(bad());
    }
    let (prefix, dest_text) = cleaned.split_at(cleaned.len() - 2);
    let to: Square = dest_text.parse().map_err(|_| bad())?;
    let mut from_file = None;
    let mut from_rank = None;
    for c in prefix.chars() {
        match c {
            'a'..='h' if from_file.is_none() => from_file = Some(c as u8 - b'a'),
            '1'..='8' if from_rank.is_none() => from_rank = Some(c as u8 - b'1'),
            _ => return Err(bad()),
        }
    }

    let matches: Vec<Move> = legal
        .iter()
        .copied()
        .filter(|m| {
            if m.to() != to || m.is_castle() || m.promotion_piece() != promotion {
                return false;
            }
            if pos.piece_at(m.from()).map(|p| p.piece_type) != Some(piece) {
                return false;
            }
            if from_file.is_some_and(|f| m.from().file() != f)
                || from_rank.is_some_and(|r| m.from().rank() != r)
            {
                return false;
            }
            if piece == PieceType::Pawn {
                // A pawn move without a file prefix is a push; with one it is a capture.
                let is_capture_form = has_capture_mark || from_file.is_some();
                if m.is_capture() != is_capture_form {
                    return false;
                }
            } else if has_capture_mark && !m.is_capture() {
                return false;
            }
            true
        })
        .collect();
    match matches.as_slice() {
        [m] => Ok(*m),
        [] => Err(NotationError::Illegal(text.to_string())),
        _ => Err(NotationError::Ambiguous(text.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::testpos::TEST_FENS;

    fn pos(fen: &str) -> Position {
        Position::from_fen(fen).unwrap()
    }

    #[test]
    fn uci_and_san_round_trip_for_all_legal_moves() {
        let mut rng = SplitMix64::new(5);
        for fen in TEST_FENS {
            let mut p = pos(fen);
            // The start position itself plus 60 plies of random play from it.
            for _ in 0..60 {
                let moves = p.legal_moves();
                if moves.is_empty() {
                    break;
                }
                for &m in &moves {
                    let uci = move_to_uci(m);
                    assert_eq!(parse_uci(&p, &uci).unwrap(), m, "{fen}: uci {uci}");
                    let san = move_to_san(&p, m);
                    assert_eq!(parse_san(&p, &san).unwrap(), m, "{fen}: san {san}");
                }
                p.make_move(moves[rng.below(moves.len() as u64) as usize]);
            }
        }
    }

    #[test]
    fn castling_accepts_both_uci_styles() {
        let kiwipete = pos(TEST_FENS[1]);
        let long_castle = parse_uci(&kiwipete, "e1c1").unwrap();
        assert!(long_castle.is_castle());
        assert_eq!(parse_uci(&kiwipete, "e1a1").unwrap(), long_castle);
        let short_castle = parse_uci(&kiwipete, "e1g1").unwrap();
        assert_eq!(parse_uci(&kiwipete, "e1h1").unwrap(), short_castle);
        // Not castleable in the start position: king-takes-rook is rejected.
        let start = Position::startpos();
        assert!(parse_uci(&start, "e1h1").is_err());
        assert!(parse_uci(&start, "e1g1").is_err());
    }

    #[test]
    fn uci_rejects_garbage() {
        let p = Position::startpos();
        for bad in ["", "e2", "e2e5", "e2e4q", "z2z3", "e2e4e5", "e7e8k", "e2é4"] {
            assert!(parse_uci(&p, bad).is_err(), "{bad:?}");
        }
        // A promotion needs its letter.
        let promo = pos("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        assert!(parse_uci(&promo, "a7a8").is_err());
        assert_eq!(parse_uci(&promo, "a7a8q").unwrap().to_string(), "a7a8q");
        assert_eq!(parse_uci(&promo, "a7a8N").unwrap().to_string(), "a7a8n");
    }

    #[test]
    fn san_disambiguation() {
        let knights = pos("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1");
        assert!(knights
            .legal_moves()
            .iter()
            .any(|m| move_to_san(&knights, *m) == "Nbd2"));
        assert!(knights
            .legal_moves()
            .iter()
            .any(|m| move_to_san(&knights, *m) == "Nfd2"));
        // Same file: rank digit.
        let rooks = pos("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1");
        let sans: Vec<String> = rooks
            .legal_moves()
            .iter()
            .map(|m| move_to_san(&rooks, *m))
            .collect();
        assert!(sans.contains(&"R1a3".to_string()), "{sans:?}");
        assert!(sans.contains(&"R5a3".to_string()), "{sans:?}");
        // Needs both file and rank.
        let queens = pos("4k3/8/8/8/8/Q7/8/Q1Q1K3 w - - 0 1");
        let sans: Vec<String> = queens
            .legal_moves()
            .iter()
            .map(|m| move_to_san(&queens, *m))
            .collect();
        assert!(sans.contains(&"Qa1b2".to_string()), "{sans:?}");
        // A pin removes the rival: only one knight can really go, so no disambiguation.
        // (The f1 knight is pinned by the h1 rook, so Nd2 is not ambiguous.)
        let pinned = pos("4k3/8/8/8/8/8/8/1N2KN1r w - - 0 1");
        let sans: Vec<String> = pinned
            .legal_moves()
            .iter()
            .map(|m| move_to_san(&pinned, *m))
            .collect();
        assert!(sans.contains(&"Nd2".to_string()), "{sans:?}");
        assert!(!sans.contains(&"Nbd2".to_string()), "{sans:?}");
    }

    #[test]
    fn san_promotion_check_and_mate() {
        let promo = pos("k7/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let sans: Vec<String> = promo
            .legal_moves()
            .iter()
            .map(|m| move_to_san(&promo, *m))
            .collect();
        assert!(sans.contains(&"e8=Q+".to_string()), "{sans:?}");
        assert!(sans.contains(&"e8=N".to_string()), "{sans:?}");
        // Scholar's mate.
        let mut p = Position::startpos();
        for san in ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6"] {
            let m = parse_san(&p, san).unwrap();
            p.make_move(m);
        }
        let mate = parse_san(&p, "Qxf7#").unwrap();
        assert_eq!(move_to_san(&p, mate), "Qxf7#");
    }

    #[test]
    fn san_parsing_is_tolerant_but_strict_about_legality() {
        let p = Position::startpos();
        assert!(parse_san(&p, "e4").is_ok());
        assert!(parse_san(&p, "e4!?").is_ok());
        assert!(parse_san(&p, "Nf3+").is_ok()); // wrong suffix is tolerated
        assert!(parse_san(&p, "Ke2").is_err());
        assert!(parse_san(&p, "e5").is_err());
        assert!(parse_san(&p, "O-O").is_err());
        assert!(parse_san(&p, "").is_err());
        assert!(parse_san(&p, "Zz9").is_err());
        let castle = pos("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        assert!(parse_san(&castle, "0-0").unwrap().is_castle());
        assert!(parse_san(&castle, "O-O-O").unwrap().is_castle());
        // Two knights can reach d2: the bare form is ambiguous.
        let knights = pos("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1");
        assert_eq!(
            parse_san(&knights, "Nd2"),
            Err(NotationError::Ambiguous("Nd2".to_string()))
        );
    }

    #[test]
    fn en_passant_san() {
        let p = pos("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        let m = parse_san(&p, "exd6").unwrap();
        assert!(m.is_en_passant());
        assert_eq!(move_to_san(&p, m), "exd6");
    }
}
