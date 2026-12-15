//! Transposition table: a cache of search results keyed by position hash.
//!
//! The table is shared by all search threads (Lazy SMP) without locks. Each 16-byte slot is
//! two atomic words: `key ^ data` and `data`. A reader recomputes the key from both words, so
//! a slot torn by two threads writing at once yields a key that does not match and is ignored
//! instead of returning another position's move or score.

use cb_core::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// How a stored score relates to the true value of the position.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Bound {
    /// Nothing stored.
    None = 0,
    /// The score is exact.
    Exact = 1,
    /// The true score is at least this (the search failed high).
    Lower = 2,
    /// The true score is at most this (the search failed low).
    Upper = 3,
}

impl Bound {
    fn from_bits(bits: u64) -> Bound {
        match bits & 3 {
            1 => Bound::Exact,
            2 => Bound::Lower,
            3 => Bound::Upper,
            _ => Bound::None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Entry {
    pub key: u64,
    pub best_move: Move,
    pub score: i16,
    pub depth: i8,
    pub bound: Bound,
    pub age: u8,
}

// Data word layout: move (bits 0-15), score (16-31), depth (32-39), bound (40-41), age (48-55).
fn pack(best_move: Move, score: i16, depth: i8, bound: Bound, age: u8) -> u64 {
    u64::from(best_move.0)
        | u64::from(score as u16) << 16
        | u64::from(depth as u8) << 32
        | (bound as u64) << 40
        | u64::from(age) << 48
}

fn unpack(key: u64, data: u64) -> Entry {
    Entry {
        key,
        best_move: Move(data as u16),
        score: (data >> 16) as u16 as i16,
        depth: (data >> 32) as u8 as i8,
        bound: Bound::from_bits(data >> 40),
        age: (data >> 48) as u8,
    }
}

#[derive(Default)]
struct Slot {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

pub struct TranspositionTable {
    slots: Vec<Slot>,
    /// `slots.len() - 1`; the length is always a power of two.
    mask: usize,
    age: AtomicU8,
}

impl TranspositionTable {
    /// A table of about `mb` megabytes (rounded down to a power-of-two slot count).
    pub fn new(mb: usize) -> TranspositionTable {
        let bytes = mb.max(1) * 1024 * 1024;
        let wanted = (bytes / std::mem::size_of::<Slot>()).max(1024);
        // Largest power of two not above `wanted`.
        let count = 1usize << (usize::BITS - 1 - wanted.leading_zeros());
        let mut slots = Vec::with_capacity(count);
        slots.resize_with(count, Slot::default);
        TranspositionTable {
            slots,
            mask: count - 1,
            age: AtomicU8::new(0),
        }
    }

    /// Empties the table. Only call it while no search is running.
    pub fn clear(&self) {
        for s in &self.slots {
            s.key_xor_data.store(0, Ordering::Relaxed);
            s.data.store(0, Ordering::Relaxed);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    /// Call at the start of every new search (once, by the main thread) so old entries can be
    /// told from fresh ones.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn slot(&self, key: u64) -> &Slot {
        &self.slots[(key as usize) & self.mask]
    }

    /// The stored entry for `key`, if there is one (the full key must match).
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let s = self.slot(key);
        let data = s.data.load(Ordering::Relaxed);
        let stored_key = s.key_xor_data.load(Ordering::Relaxed) ^ data;
        let e = unpack(stored_key, data);
        (e.bound != Bound::None && stored_key == key).then_some(e)
    }

    /// Stores a result, always replacing whatever was in the slot.
    pub fn store(&self, key: u64, best_move: Move, score: i16, depth: i8, bound: Bound) {
        let data = pack(
            best_move,
            score,
            depth,
            bound,
            self.age.load(Ordering::Relaxed),
        );
        let s = self.slot(key);
        s.key_xor_data.store(key ^ data, Ordering::Relaxed);
        s.data.store(data, Ordering::Relaxed);
    }

    /// How full the table is, in permille, estimated from the first 1000 slots.
    pub fn hashfull(&self) -> u32 {
        let sample = self.slots.len().min(1000);
        let used = self.slots[..sample]
            .iter()
            .filter(|s| Bound::from_bits(s.data.load(Ordering::Relaxed) >> 40) != Bound::None)
            .count();
        (used * 1000 / sample) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn store_and_probe() {
        let tt = TranspositionTable::new(1);
        assert!(tt.len().is_power_of_two());
        assert!(tt.probe(12345).is_none());
        let m = Move(0x1234);
        tt.store(12345, m, -42, 7, Bound::Lower);
        let e = tt.probe(12345).unwrap();
        assert_eq!(
            (e.best_move, e.score, e.depth, e.bound),
            (m, -42, 7, Bound::Lower)
        );
        // A different key in the same slot does not match.
        let other = 12345 + tt.len() as u64;
        assert!(tt.probe(other).is_none());
        tt.clear();
        assert!(tt.probe(12345).is_none());
    }

    #[test]
    fn packing_round_trips_extreme_values() {
        let tt = TranspositionTable::new(1);
        for (score, depth) in [(i16::MIN, i8::MIN), (i16::MAX, i8::MAX), (-1, -1), (0, 0)] {
            for bound in [Bound::Exact, Bound::Lower, Bound::Upper] {
                tt.store(99, Move(0xFFFF), score, depth, bound);
                let e = tt.probe(99).unwrap();
                assert_eq!(
                    (e.best_move, e.score, e.depth, e.bound),
                    (Move(0xFFFF), score, depth, bound)
                );
            }
        }
    }

    #[test]
    fn slots_stay_sixteen_bytes() {
        assert_eq!(std::mem::size_of::<Slot>(), 16);
    }

    #[test]
    fn bigger_tables_have_more_slots() {
        let small = TranspositionTable::new(1).len();
        let big = TranspositionTable::new(16).len();
        assert!(big >= small * 8);
        assert!(big.is_power_of_two());
    }

    #[test]
    fn hashfull_counts_used_slots() {
        let tt = TranspositionTable::new(1);
        assert_eq!(tt.hashfull(), 0);
        for key in 1..=2000u64 {
            tt.store(key, Move::NULL, 0, 1, Bound::Exact);
        }
        assert!(tt.hashfull() > 0);
    }

    /// Eight threads hammer a tiny table (many keys per slot) with stores and probes. Every
    /// entry a probe returns must be one that was stored for that key: each thread derives the
    /// data from the key, so a torn or foreign entry shows up as a mismatch.
    #[test]
    fn concurrent_stores_never_return_a_foreign_entry() {
        let tt = Arc::new(TranspositionTable::new(1));
        let expected = |key: u64| {
            let m = Move((key >> 7) as u16);
            let score = (key >> 23) as i16;
            let depth = ((key >> 39) as i8) & 63;
            (m, score, depth)
        };
        let handles: Vec<_> = (0..8u64)
            .map(|t| {
                let tt = Arc::clone(&tt);
                std::thread::spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t + 1);
                    let mut hits = 0u64;
                    for _ in 0..400_000 {
                        // xorshift64: random keys, all threads sharing the same small table.
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let key = x | 1;
                        let (m, score, depth) = expected(key);
                        tt.store(key, m, score, depth, Bound::Exact);
                        let probe_key = x.rotate_left(17) | 1;
                        if let Some(e) = tt.probe(probe_key) {
                            assert_eq!(e.key, probe_key);
                            assert_eq!((e.best_move, e.score, e.depth), expected(probe_key));
                            hits += 1;
                        }
                        if let Some(e) = tt.probe(key) {
                            assert_eq!((e.best_move, e.score, e.depth), expected(key));
                            hits += 1;
                        }
                    }
                    hits
                })
            })
            .collect();
        let hits: u64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(hits > 0);
    }
}
