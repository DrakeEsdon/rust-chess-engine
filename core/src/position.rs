//! The [`Position`] type: everything needed to describe a chess position.

use crate::types::{Bitboard, CastlingRights, Color, Piece, PieceType, Square};
use crate::zobrist;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Position {
    /// `pieces[color][piece_type]`
    pub pieces: [[Bitboard; 6]; 2],
    /// All pieces of each color.
    pub occupied_by: [Bitboard; 2],
    /// All pieces.
    pub occupied: Bitboard,
    /// What stands on each square.
    pub mailbox: [Option<Piece>; 64],
    pub side_to_move: Color,
    pub castling: CastlingRights,
    /// Set only when the side to move has a pawn that could capture en passant (this is what
    /// the hash is based on, so it agrees with other tools that use the same convention).
    pub ep_square: Option<Square>,
    /// Plies since the last capture or pawn move.
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    /// Zobrist hash, always kept up to date.
    pub hash: u64,
}

impl Position {
    /// A board with no pieces, White to move. The hash is zero-based and only correct after
    /// [`Position::compute_hash_from_scratch`] is stored by the caller.
    pub fn empty() -> Position {
        Position {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            occupied_by: [Bitboard::EMPTY; 2],
            occupied: Bitboard::EMPTY,
            mailbox: [None; 64],
            side_to_move: Color::White,
            castling: CastlingRights::NONE,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
        }
    }

    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index()]
    }

    pub fn pieces_of(&self, color: Color, piece_type: PieceType) -> Bitboard {
        self.pieces[color.index()][piece_type.index()]
    }

    /// Puts a piece on an empty square, updating bitboards, mailbox and the hash.
    pub fn put_piece(&mut self, sq: Square, piece: Piece) {
        debug_assert!(self.mailbox[sq.index()].is_none());
        let bb = sq.bb();
        self.pieces[piece.color.index()][piece.piece_type.index()] |= bb;
        self.occupied_by[piece.color.index()] |= bb;
        self.occupied |= bb;
        self.mailbox[sq.index()] = Some(piece);
        self.hash ^= zobrist::keys().piece[piece.index()][sq.index()];
    }

    /// Removes and returns the piece on a square (if any), updating everything.
    pub fn remove_piece(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.mailbox[sq.index()]?;
        let bb = sq.bb();
        self.pieces[piece.color.index()][piece.piece_type.index()] ^= bb;
        self.occupied_by[piece.color.index()] ^= bb;
        self.occupied ^= bb;
        self.mailbox[sq.index()] = None;
        self.hash ^= zobrist::keys().piece[piece.index()][sq.index()];
        Some(piece)
    }

    /// The square of `color`'s king. Every legal position has exactly one.
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces_of(color, PieceType::King).lsb()
    }

    /// Whether a pawn of `capturer` stands next to the pawn that could be captured en passant
    /// on `ep` (the square the double-pushed pawn skipped). This ignores pins on purpose: it
    /// is the rule that decides whether the en-passant square is recorded and hashed.
    pub fn ep_capture_possible(&self, ep: Square, capturer: Color) -> bool {
        let from_rank = match capturer {
            Color::White => i16::from(ep.rank()) - 1,
            Color::Black => i16::from(ep.rank()) + 1,
        };
        if !(0..8).contains(&from_rank) {
            return false;
        }
        let pawns = self.pieces_of(capturer, PieceType::Pawn);
        [-1i16, 1].iter().any(|d| {
            let file = i16::from(ep.file()) + d;
            (0..8).contains(&file) && pawns.contains(Square::new(file as u8, from_rank as u8))
        })
    }

    /// The same position seen from the other side: colors swapped, board mirrored top to
    /// bottom, side to move flipped. A symmetric evaluation gives the same score for both.
    pub fn color_flipped(&self) -> Position {
        let mut out = Position::empty();
        for (sq, slot) in self.mailbox.iter().enumerate() {
            if let Some(p) = slot {
                out.put_piece(
                    Square(sq as u8 ^ 56),
                    Piece::new(p.color.flip(), p.piece_type),
                );
            }
        }
        out.side_to_move = self.side_to_move.flip();
        let c = self.castling;
        let mut rights = 0;
        for (from, to) in [
            (CastlingRights::WK, CastlingRights::BK),
            (CastlingRights::WQ, CastlingRights::BQ),
            (CastlingRights::BK, CastlingRights::WK),
            (CastlingRights::BQ, CastlingRights::WQ),
        ] {
            if c.has(from) {
                rights |= to;
            }
        }
        out.castling = CastlingRights(rights);
        out.ep_square = self.ep_square.map(|sq| Square(sq.0 ^ 56));
        out.halfmove_clock = self.halfmove_clock;
        out.fullmove_number = self.fullmove_number;
        out.hash = out.compute_hash_from_scratch();
        out
    }

    /// Computes the Zobrist hash from nothing but the position's fields. Used to initialise
    /// the hash and to check the incrementally updated one in tests.
    pub fn compute_hash_from_scratch(&self) -> u64 {
        let keys = zobrist::keys();
        let mut h = 0u64;
        for (sq, slot) in self.mailbox.iter().enumerate() {
            if let Some(p) = slot {
                h ^= keys.piece[p.index()][sq];
            }
        }
        h ^= keys.castling[self.castling.0 as usize];
        if let Some(ep) = self.ep_square {
            h ^= keys.ep_file[ep.file() as usize];
        }
        if self.side_to_move == Color::Black {
            h ^= keys.side;
        }
        h
    }
}
