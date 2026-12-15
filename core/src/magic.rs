//! Magic bitboards for sliding pieces, with the magic numbers found by our own search.
//!
//! Idea: the squares that matter for a rook or bishop on `sq` are only the "relevant"
//! squares along its rays (edges excluded, since a blocker on the last square of a ray does
//! not change the attack set). Multiplying the occupied relevant squares by a suitable
//! magic number and keeping the top bits gives a small index that is unique for every
//! distinct attack set, so one table lookup replaces walking the rays.

use crate::rng::SplitMix64;
use crate::types::{Bitboard, Square};

/// Which kind of slider a table is for.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Slider {
    Rook,
    Bishop,
}

const ROOK_DIRS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn dirs(kind: Slider) -> &'static [(i8, i8); 4] {
    match kind {
        Slider::Rook => &ROOK_DIRS,
        Slider::Bishop => &BISHOP_DIRS,
    }
}

/// Squares reached from `sq` in one direction, nearest first, up to the board edge.
fn ray(sq: Square, (df, dr): (i8, i8)) -> Vec<Square> {
    let mut out = Vec::new();
    let mut f = sq.file() as i8 + df;
    let mut r = sq.rank() as i8 + dr;
    while (0..8).contains(&f) && (0..8).contains(&r) {
        out.push(Square::new(f as u8, r as u8));
        f += df;
        r += dr;
    }
    out
}

/// The relevant-occupancy mask: every ray square except the last one on each ray.
pub fn relevant_mask(kind: Slider, sq: Square) -> Bitboard {
    let mut mask = Bitboard::EMPTY;
    for &d in dirs(kind) {
        let mut squares = ray(sq, d);
        squares.pop();
        for s in squares {
            mask.set(s);
        }
    }
    mask
}

/// Slow reference: walk each ray until the first blocker (included).
pub fn slow_attacks(kind: Slider, sq: Square, occ: Bitboard) -> Bitboard {
    let mut attacks = Bitboard::EMPTY;
    for &d in dirs(kind) {
        for s in ray(sq, d) {
            attacks.set(s);
            if occ.contains(s) {
                break;
            }
        }
    }
    attacks
}

#[derive(Copy, Clone, Debug)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

/// Lookup tables for one kind of slider, all 64 squares.
pub struct SliderTable {
    magics: [Magic; 64],
    attacks: Vec<Bitboard>,
}

impl SliderTable {
    /// Searches magic numbers for every square (deterministic: fixed seed) and builds the
    /// attack tables.
    pub fn new(kind: Slider, rng: &mut SplitMix64) -> SliderTable {
        let mut magics = [Magic {
            mask: 0,
            magic: 0,
            shift: 0,
            offset: 0,
        }; 64];
        let mut attacks: Vec<Bitboard> = Vec::new();
        for (i, slot) in magics.iter_mut().enumerate() {
            let sq = Square(i as u8);
            let mask = relevant_mask(kind, sq);
            let (magic, table) = find_magic(kind, sq, mask, rng);
            *slot = Magic {
                mask: mask.0,
                magic,
                shift: 64 - mask.count(),
                offset: attacks.len(),
            };
            attacks.extend(table);
        }
        SliderTable { magics, attacks }
    }

    /// Attack set of a slider on `sq` given the occupied squares `occ`.
    #[inline]
    pub fn lookup(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let m = &self.magics[sq.index()];
        let index = ((occ.0 & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        self.attacks[m.offset + index]
    }
}

/// Tries random sparse numbers until one maps every occupancy subset of `mask` to a table
/// slot without two different attack sets sharing a slot.
fn find_magic(
    kind: Slider,
    sq: Square,
    mask: Bitboard,
    rng: &mut SplitMix64,
) -> (u64, Vec<Bitboard>) {
    let bits = mask.count();
    let shift = 64 - bits;
    let size = 1usize << bits;

    // Every subset of the mask (carry-rippler enumeration) with its reference attacks.
    let mut occupancies = Vec::with_capacity(size);
    let mut reference = Vec::with_capacity(size);
    let mut subset = 0u64;
    loop {
        occupancies.push(subset);
        reference.push(slow_attacks(kind, sq, Bitboard(subset)));
        subset = subset.wrapping_sub(mask.0) & mask.0;
        if subset == 0 {
            break;
        }
    }

    let mut table = vec![Bitboard::EMPTY; size];
    let mut stamp = vec![0u32; size];
    let mut attempt = 0u32;
    loop {
        let magic = rng.sparse_u64();
        // Cheap rejection: good magics spread the mask bits into the top byte.
        if (mask.0.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt += 1;
        let mut ok = true;
        for (&occ, &attacks) in occupancies.iter().zip(&reference) {
            let index = (occ.wrapping_mul(magic) >> shift) as usize;
            if stamp[index] != attempt {
                stamp[index] = attempt;
                table[index] = attacks;
            } else if table[index] != attacks {
                ok = false;
                break;
            }
        }
        if ok {
            return (magic, table);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_sizes_match_known_totals() {
        // Every rook mask has 10-12 bits and every bishop mask has 5-9 bits.
        let mut rook_total = 0;
        let mut bishop_total = 0;
        for i in 0..64 {
            let sq = Square(i);
            let r = relevant_mask(Slider::Rook, sq).count();
            let b = relevant_mask(Slider::Bishop, sq).count();
            assert!((10..=12).contains(&r), "rook mask on {sq}: {r}");
            assert!((5..=9).contains(&b), "bishop mask on {sq}: {b}");
            rook_total += 1usize << r;
            bishop_total += 1usize << b;
        }
        assert_eq!(rook_total, 102_400);
        assert_eq!(bishop_total, 5_248);
    }

    #[test]
    fn slow_attacks_stop_at_blockers() {
        let a1 = Square(0);
        let blocker: Square = "a4".parse().unwrap();
        let attacks = slow_attacks(Slider::Rook, a1, blocker.bb());
        assert!(attacks.contains("a4".parse().unwrap()));
        assert!(!attacks.contains("a5".parse().unwrap()));
        assert!(attacks.contains("h1".parse().unwrap()));
    }
}
