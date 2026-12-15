//! Zobrist hashing keys: one random 64-bit number per feature of a position.
//!
//! A position's hash is the XOR of the keys of all its features, so a move only needs to
//! XOR out the features that disappeared and XOR in the ones that appeared.

use crate::rng::SplitMix64;
use std::sync::OnceLock;

/// Fixed seed: the keys are identical on every run, on every machine.
const SEED: u64 = 0x5EED_C0DE_C4E5_5B07;

pub struct Keys {
    /// `piece[Piece::index()][square]`
    pub piece: [[u64; 64]; 12],
    /// Indexed by the 4-bit castling rights value.
    pub castling: [u64; 16],
    /// Indexed by the file of the en-passant square.
    pub ep_file: [u64; 8],
    /// XORed in when Black is to move.
    pub side: u64,
}

fn build() -> Keys {
    let mut rng = SplitMix64::new(SEED);
    let mut piece = [[0u64; 64]; 12];
    for row in piece.iter_mut() {
        for key in row.iter_mut() {
            *key = rng.next_u64();
        }
    }
    let mut castling = [0u64; 16];
    for key in castling.iter_mut() {
        *key = rng.next_u64();
    }
    // The empty-rights entry must be zero so that "no rights" contributes nothing.
    castling[0] = 0;
    let mut ep_file = [0u64; 8];
    for key in ep_file.iter_mut() {
        *key = rng.next_u64();
    }
    let side = rng.next_u64();
    Keys {
        piece,
        castling,
        ep_file,
        side,
    }
}

/// The global key table, built on first use.
pub fn keys() -> &'static Keys {
    static KEYS: OnceLock<Keys> = OnceLock::new();
    KEYS.get_or_init(build)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_deterministic_and_distinct() {
        let a = build();
        let b = build();
        assert_eq!(a.piece[3][17], b.piece[3][17]);
        assert_eq!(a.side, b.side);
        let mut all: Vec<u64> = a.piece.iter().flatten().copied().collect();
        all.extend(a.castling.iter().skip(1));
        all.extend(a.ep_file);
        all.push(a.side);
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n, "duplicate Zobrist keys");
        assert!(all.iter().all(|&k| k != 0));
    }
}
