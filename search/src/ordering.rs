//! Quiet-move ordering heuristics: killer moves, history and counter-moves.

use crate::search::MAX_PLY;
use cb_core::{Color, Move, Piece, Square};

/// History values stay within +-HISTORY_MAX (gravity formula).
pub const HISTORY_MAX: i32 = 16_384;
const MAX_BONUS: i32 = 1_200;

pub const KILLER_1: i32 = 80_000;
pub const KILLER_2: i32 = 79_000;
pub const COUNTER: i32 = 78_000;

pub struct Heuristics {
    killers: Vec<[Move; 2]>,
    /// `history[color][from][to]`
    history: Box<[[[i32; 64]; 64]; 2]>,
    /// `counter[piece][to]` of the opponent's previous move: the quiet move that refuted it.
    counter: Box<[[Move; 64]; 12]>,
}

impl Default for Heuristics {
    fn default() -> Heuristics {
        Heuristics::new()
    }
}

impl Heuristics {
    pub fn new() -> Heuristics {
        Heuristics {
            killers: vec![[Move::NULL; 2]; MAX_PLY + 2],
            history: Box::new([[[0; 64]; 64]; 2]),
            counter: Box::new([[Move::NULL; 64]; 12]),
        }
    }

    /// Forget everything (`ucinewgame`).
    pub fn clear(&mut self) {
        *self = Heuristics::new();
    }

    /// At the start of a new search: halve history, drop the killers.
    pub fn new_search(&mut self) {
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for h in row.iter_mut() {
                    *h /= 2;
                }
            }
        }
        for k in self.killers.iter_mut() {
            *k = [Move::NULL; 2];
        }
    }

    pub fn history(&self, side: Color, m: Move) -> i32 {
        self.history[side.index()][m.from().index()][m.to().index()]
    }

    pub fn killers(&self, ply: usize) -> [Move; 2] {
        self.killers[ply]
    }

    /// The stored refutation of the opponent's previous move (`piece` now standing on `to`).
    pub fn counter_move(&self, prev: Option<(Piece, Square)>) -> Move {
        prev.map_or(Move::NULL, |(p, sq)| self.counter[p.index()][sq.index()])
    }

    /// Ordering score of a quiet move.
    pub fn quiet_score(&self, side: Color, m: Move, ply: usize, counter: Move) -> i32 {
        let [k1, k2] = self.killers[ply];
        if m == k1 {
            KILLER_1
        } else if m == k2 {
            KILLER_2
        } else if m == counter {
            COUNTER
        } else {
            self.history(side, m)
        }
    }

    fn adjust(&mut self, side: Color, m: Move, bonus: i32) {
        let h = &mut self.history[side.index()][m.from().index()][m.to().index()];
        *h += bonus - *h * bonus.abs() / HISTORY_MAX;
    }

    /// A quiet move `m` caused a beta cutoff at `depth`; `tried` are the quiet moves searched
    /// before it at this node.
    pub fn record_cutoff(
        &mut self,
        side: Color,
        m: Move,
        depth: i32,
        ply: usize,
        prev: Option<(Piece, Square)>,
        tried: &[Move],
    ) {
        if self.killers[ply][0] != m {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = m;
        }
        let bonus = (depth * depth).min(MAX_BONUS);
        self.adjust(side, m, bonus);
        for &q in tried {
            self.adjust(side, q, -bonus);
        }
        if let Some((p, sq)) = prev {
            self.counter[p.index()][sq.index()] = m;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_is_bounded_and_killers_rotate() {
        let mut h = Heuristics::new();
        let a = Move(0x0001 | (8 << 6));
        let b = Move(0x0002 | (9 << 6));
        for _ in 0..10_000 {
            h.record_cutoff(Color::White, a, 30, 3, None, &[b]);
        }
        assert!(h.history(Color::White, a) > 0 && h.history(Color::White, a) <= HISTORY_MAX);
        assert!(h.history(Color::White, b) < 0 && h.history(Color::White, b) >= -HISTORY_MAX);
        assert_eq!(h.killers(3), [a, Move::NULL]);
        h.record_cutoff(Color::White, b, 5, 3, None, &[]);
        assert_eq!(h.killers(3), [b, a]);
        h.new_search();
        assert_eq!(h.killers(3), [Move::NULL; 2]);
    }
}
