//! Making and unmaking moves, with incremental updates of every field including the hash.

use crate::moves::Move;
use crate::position::Position;
use crate::types::{CastlingRights, Color, Piece, PieceType, Square};
use crate::zobrist;

/// What `unmake_move` needs to restore the previous position.
#[derive(Copy, Clone, Debug)]
pub struct Undo {
    pub captured: Option<Piece>,
    pub castling: CastlingRights,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u32,
    pub hash: u64,
}

/// Castling rights lost when a piece moves from or to this square.
fn castling_loss_mask(sq: Square) -> u8 {
    match sq.0 {
        0 => CastlingRights::WQ,                       // a1
        4 => CastlingRights::WK | CastlingRights::WQ,  // e1
        7 => CastlingRights::WK,                       // h1
        56 => CastlingRights::BQ,                      // a8
        60 => CastlingRights::BK | CastlingRights::BQ, // e8
        63 => CastlingRights::BK,                      // h8
        _ => 0,
    }
}

impl Position {
    /// Plays a legal (or at least pseudo-legal) move and returns what is needed to undo it.
    pub fn make_move(&mut self, m: Move) -> Undo {
        let keys = zobrist::keys();
        let undo = Undo {
            captured: None,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        let mut undo = undo;

        let us = self.side_to_move;
        let them = us.flip();
        let from = m.from();
        let to = m.to();

        // Take the old castling rights and en-passant square out of the hash.
        self.hash ^= keys.castling[self.castling.0 as usize];
        if let Some(ep) = self.ep_square {
            self.hash ^= keys.ep_file[ep.file() as usize];
        }

        let piece = self
            .remove_piece(from)
            .expect("a move must start on an occupied square");

        if m.is_en_passant() {
            let victim = Square::new(to.file(), from.rank());
            undo.captured = self.remove_piece(victim);
        } else if m.is_capture() {
            undo.captured = self.remove_piece(to);
        }

        let placed = match m.promotion_piece() {
            Some(pt) => Piece::new(us, pt),
            None => piece,
        };
        self.put_piece(to, placed);

        if m.is_castle() {
            let rank = from.rank();
            let (rook_from, rook_to) = if m.to().file() == 6 {
                (Square::new(7, rank), Square::new(5, rank))
            } else {
                (Square::new(0, rank), Square::new(3, rank))
            };
            let rook = self
                .remove_piece(rook_from)
                .expect("castling needs a rook on its home square");
            self.put_piece(rook_to, rook);
        }

        self.castling
            .remove(castling_loss_mask(from) | castling_loss_mask(to));

        // Fresh en-passant square after a double push, only if the opponent can use it.
        self.ep_square = None;
        if m.is_double_push() {
            let ep = Square::new(from.file(), (from.rank() + to.rank()) / 2);
            if self.ep_capture_possible(ep, them) {
                self.ep_square = Some(ep);
            }
        }

        if piece.piece_type == PieceType::Pawn || m.is_capture() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }

        self.side_to_move = them;
        self.hash ^= keys.side;
        self.hash ^= keys.castling[self.castling.0 as usize];
        if let Some(ep) = self.ep_square {
            self.hash ^= keys.ep_file[ep.file() as usize];
        }
        undo
    }

    /// Takes back `m`, which must be the last move made, using the `Undo` it returned.
    pub fn unmake_move(&mut self, m: Move, undo: Undo) {
        let them = self.side_to_move;
        let us = them.flip();
        self.side_to_move = us;
        let from = m.from();
        let to = m.to();

        let on_to = self
            .remove_piece(to)
            .expect("the moved piece must be on the destination square");
        let original = if m.is_promotion() {
            Piece::new(us, PieceType::Pawn)
        } else {
            on_to
        };
        self.put_piece(from, original);

        if m.is_castle() {
            let rank = from.rank();
            let (rook_from, rook_to) = if to.file() == 6 {
                (Square::new(7, rank), Square::new(5, rank))
            } else {
                (Square::new(0, rank), Square::new(3, rank))
            };
            let rook = self
                .remove_piece(rook_to)
                .expect("the castled rook must be on its destination square");
            self.put_piece(rook_from, rook);
        }

        if let Some(captured) = undo.captured {
            if m.is_en_passant() {
                self.put_piece(Square::new(to.file(), from.rank()), captured);
            } else {
                self.put_piece(to, captured);
            }
        }

        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        if us == Color::Black {
            self.fullmove_number -= 1;
        }
        self.hash = undo.hash;
    }

    /// Passes the turn (used by null-move pruning). The position must not be in check.
    pub fn make_null_move(&mut self) -> Undo {
        let keys = zobrist::keys();
        let undo = Undo {
            captured: None,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        if let Some(ep) = self.ep_square {
            self.hash ^= keys.ep_file[ep.file() as usize];
        }
        self.ep_square = None;
        self.halfmove_clock += 1;
        if self.side_to_move == Color::Black {
            self.fullmove_number += 1;
        }
        self.side_to_move = self.side_to_move.flip();
        self.hash ^= keys.side;
        undo
    }

    pub fn unmake_null_move(&mut self, undo: Undo) {
        self.side_to_move = self.side_to_move.flip();
        if self.side_to_move == Color::Black {
            self.fullmove_number -= 1;
        }
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::testpos::TEST_FENS;

    #[test]
    fn make_then_unmake_restores_everything() {
        for fen in TEST_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            let before = pos.clone();
            for &m in &pos.legal_moves() {
                let undo = pos.make_move(m);
                assert_eq!(
                    pos.hash,
                    pos.compute_hash_from_scratch(),
                    "{fen} after {m:?}"
                );
                pos.unmake_move(m, undo);
                assert_eq!(pos, before, "{fen}: unmake of {m:?} did not restore");
                assert_eq!(pos.to_fen(), fen);
            }
        }
    }

    #[test]
    fn null_move_round_trip() {
        let mut pos = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let before = pos.clone();
        let undo = pos.make_null_move();
        assert_eq!(pos.side_to_move, Color::Black);
        assert_eq!(pos.ep_square, None);
        assert_eq!(pos.hash, pos.compute_hash_from_scratch());
        pos.unmake_null_move(undo);
        assert_eq!(pos, before);
    }

    #[test]
    fn random_playouts_keep_the_hash_and_undo_consistent() {
        let mut rng = SplitMix64::new(2024);
        let mut plies = 0u32;
        for game in 0..300 {
            let fen = TEST_FENS[game % TEST_FENS.len()];
            let mut pos = Position::from_fen(fen).unwrap();
            let mut history: Vec<(Move, Undo)> = Vec::new();
            for _ in 0..150 {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let m = moves[rng.below(moves.len() as u64) as usize];
                let snapshot = pos.clone();
                let undo = pos.make_move(m);
                assert_eq!(
                    pos.hash,
                    pos.compute_hash_from_scratch(),
                    "{fen} after {m:?}"
                );
                // Every tenth ply, check that unmake restores exactly, then replay the move.
                if plies.is_multiple_of(10) {
                    let mut copy = pos.clone();
                    copy.unmake_move(m, undo);
                    assert_eq!(copy, snapshot);
                }
                history.push((m, undo));
                plies += 1;
            }
            // Unwind the whole game and compare to the starting position.
            while let Some((m, undo)) = history.pop() {
                pos.unmake_move(m, undo);
            }
            assert_eq!(pos, Position::from_fen(fen).unwrap());
        }
        assert!(plies > 10_000, "only {plies} plies played");
    }

    #[test]
    fn castling_rights_and_rook_moves() {
        let mut pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let castle = pos
            .legal_moves()
            .iter()
            .copied()
            .find(|m| m.is_castle() && m.to().file() == 6)
            .unwrap();
        pos.make_move(castle);
        assert_eq!(pos.to_fen(), "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");
        // Capturing a rook on its home square removes the opponent's right.
        let mut pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let rxa8 = pos
            .legal_moves()
            .iter()
            .copied()
            .find(|m| m.to().to_string() == "a8")
            .unwrap();
        pos.make_move(rxa8);
        assert!(!pos.castling.has(CastlingRights::BQ));
        assert!(pos.castling.has(CastlingRights::BK));
        assert!(!pos.castling.has(CastlingRights::WQ));
    }

    #[test]
    fn en_passant_square_only_after_capturable_double_push() {
        // Black pawn on d4 can capture a white pawn that double-pushes from e2.
        let mut pos = Position::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1").unwrap();
        let push = pos
            .legal_moves()
            .iter()
            .copied()
            .find(|m| m.is_double_push())
            .unwrap();
        pos.make_move(push);
        assert_eq!(pos.ep_square, Some("e3".parse().unwrap()));
        // With no black pawn next to it, no en-passant square is recorded.
        let mut pos = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let push = pos
            .legal_moves()
            .iter()
            .copied()
            .find(|m| m.is_double_push())
            .unwrap();
        pos.make_move(push);
        assert_eq!(pos.ep_square, None);
    }
}
