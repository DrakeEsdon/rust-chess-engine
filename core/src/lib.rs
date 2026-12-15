//! Core chess types and rules: board, move generation, notation.

pub mod attacks;
pub mod fen;
pub mod magic;
pub mod makemove;
pub mod movegen;
pub mod moves;
pub mod notation;
pub mod perft;
pub mod position;
#[cfg(test)]
mod reference;
pub mod rng;
pub mod see;
pub mod testpos;
pub mod types;
pub mod zobrist;

pub use makemove::Undo;
pub use movegen::{generate_captures, generate_legal};
pub use moves::{Move, MoveList};
pub use position::Position;
pub use types::{Bitboard, CastlingRights, Color, Piece, PieceType, Square};
