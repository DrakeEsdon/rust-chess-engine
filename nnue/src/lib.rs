//! NNUE evaluation: loading the quantized network and evaluating positions with
//! incrementally updated accumulators. The architecture and file format are described in
//! the README.

use cb_core::{Color, Move, Piece, PieceType, Position, Square};
use std::fmt;
use std::path::Path;

pub const HIDDEN: usize = 256;
pub const NUM_FEATURES: usize = 768;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
const MAGIC: &[u8; 4] = b"CBNN";
const VERSION: u32 = 1;
const HEADER: usize = 24;
/// Largest output weight accepted (keeps the i32 chunk sums in `screlu_dot` from overflowing).
const MAX_OUT_W: i32 = 2000;

#[derive(Debug)]
pub enum NetError {
    Io(std::io::Error),
    BadMagic,
    BadHeader(String),
    BadSize { expected: usize, found: usize },
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetError::Io(e) => write!(f, "cannot read network file: {e}"),
            NetError::BadMagic => write!(f, "not a CBNN network file"),
            NetError::BadHeader(s) => write!(f, "unsupported network: {s}"),
            NetError::BadSize { expected, found } => {
                write!(f, "network file is {found} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for NetError {}

/// The quantized network.
pub struct Network {
    /// Feature-major: the `HIDDEN` weights of feature `f` start at `f * HIDDEN`.
    ft_w: Vec<i16>,
    ft_b: Vec<i16>,
    /// First `HIDDEN` for the side to move, then `HIDDEN` for the other side.
    out_w: Vec<i16>,
    out_b: i32,
}

fn read_u32(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}

fn read_i16s(data: &[u8], at: usize, count: usize) -> Vec<i16> {
    let (pairs, _) = data[at..at + 2 * count].as_chunks::<2>();
    pairs.iter().map(|&c| i16::from_le_bytes(c)).collect()
}

impl Network {
    pub fn from_bytes(data: &[u8]) -> Result<Network, NetError> {
        if data.len() < HEADER || &data[0..4] != MAGIC {
            return Err(NetError::BadMagic);
        }
        let (version, hidden) = (read_u32(data, 4), read_u32(data, 8) as usize);
        let (qa, qb, scale) = (read_u32(data, 12), read_u32(data, 16), read_u32(data, 20));
        if version != VERSION {
            return Err(NetError::BadHeader(format!("format version {version}")));
        }
        if hidden != HIDDEN {
            return Err(NetError::BadHeader(format!(
                "hidden size {hidden}, this engine is built for {HIDDEN}"
            )));
        }
        if (qa as i32, qb as i32, scale as i32) != (QA, QB, SCALE) {
            return Err(NetError::BadHeader(format!(
                "quantization {qa}/{qb}/{scale}"
            )));
        }
        let expected = HEADER + 2 * (NUM_FEATURES * HIDDEN + HIDDEN + 2 * HIDDEN) + 4;
        if data.len() != expected {
            return Err(NetError::BadSize {
                expected,
                found: data.len(),
            });
        }
        let mut at = HEADER;
        let ft_w = read_i16s(data, at, NUM_FEATURES * HIDDEN);
        at += 2 * NUM_FEATURES * HIDDEN;
        let ft_b = read_i16s(data, at, HIDDEN);
        at += 2 * HIDDEN;
        let out_w = read_i16s(data, at, 2 * HIDDEN);
        at += 4 * HIDDEN;
        let out_b = i32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        if out_w.iter().any(|w| i32::from(*w).abs() > MAX_OUT_W) {
            return Err(NetError::BadHeader(format!(
                "output weights above {MAX_OUT_W} (not clipped during training?)"
            )));
        }
        Ok(Network {
            ft_w,
            ft_b,
            out_w,
            out_b,
        })
    }

    pub fn load(path: &Path) -> Result<Network, NetError> {
        Network::from_bytes(&std::fs::read(path).map_err(NetError::Io)?)
    }

    fn column(&self, feature: usize) -> &[i16] {
        &self.ft_w[feature * HIDDEN..(feature + 1) * HIDDEN]
    }

    /// Evaluation in centipawns from the point of view of `side_to_move`.
    pub fn evaluate(&self, acc: &Accumulator, side_to_move: Color) -> i32 {
        let own = &acc.v[side_to_move.index()];
        let other = &acc.v[side_to_move.flip().index()];
        let sum = screlu_dot(own, &self.out_w[..HIDDEN]) + screlu_dot(other, &self.out_w[HIDDEN..]);
        let sum = sum / QA as i64 + self.out_b as i64;
        (sum * SCALE as i64 / (QA as i64 * QB as i64)) as i32
    }
}

/// `sum(clamp(v, 0, QA)^2 * w)`, accumulated in i32 chunks of 16 and then in i64. A chunk
/// cannot overflow because loading rejects output weights above `MAX_OUT_W`:
/// `16 * 255^2 * 2000 < 2^31`. (Clipped training weights quantize to at most 127.)
fn screlu_dot(acc: &[i16; HIDDEN], w: &[i16]) -> i64 {
    let mut total = 0i64;
    let (acc_chunks, _) = acc.as_chunks::<16>();
    let (w_chunks, _) = w.as_chunks::<16>();
    for (a, b) in acc_chunks.iter().zip(w_chunks) {
        let mut part = 0i32;
        for (&x, &y) in a.iter().zip(b) {
            let v = i32::from(x).clamp(0, QA);
            part += v * v * i32::from(y);
        }
        total += i64::from(part);
    }
    total
}

/// Feature index of `piece` on `sq` as seen from `persp`.
pub fn feature_index(persp: Color, piece: Piece, sq: Square) -> usize {
    let rel_color = usize::from(piece.color != persp);
    let rel_sq = match persp {
        Color::White => sq.index(),
        Color::Black => sq.index() ^ 56,
    };
    rel_color * 384 + piece.piece_type.index() * 64 + rel_sq
}

/// The first-layer values for both perspectives (index 0 = White's view, 1 = Black's).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Accumulator {
    pub v: [[i16; HIDDEN]; 2],
}

impl fmt::Debug for Accumulator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Accumulator({:?}.., {:?}..)",
            &self.v[0][..4],
            &self.v[1][..4]
        )
    }
}

impl Accumulator {
    /// Builds both perspectives from scratch.
    pub fn refresh(net: &Network, pos: &Position) -> Accumulator {
        let mut acc = Accumulator {
            v: [[0; HIDDEN]; 2],
        };
        for persp in Color::ALL {
            acc.v[persp.index()].copy_from_slice(&net.ft_b);
        }
        for sq in pos.occupied {
            let piece = pos.piece_at(sq).expect("occupied square has a piece");
            acc.add(net, piece, sq);
        }
        acc
    }

    fn add(&mut self, net: &Network, piece: Piece, sq: Square) {
        for persp in Color::ALL {
            let col = net.column(feature_index(persp, piece, sq));
            for (v, w) in self.v[persp.index()].iter_mut().zip(col) {
                *v = v.wrapping_add(*w);
            }
        }
    }

    fn sub(&mut self, net: &Network, piece: Piece, sq: Square) {
        for persp in Color::ALL {
            let col = net.column(feature_index(persp, piece, sq));
            for (v, w) in self.v[persp.index()].iter_mut().zip(col) {
                *v = v.wrapping_sub(*w);
            }
        }
    }

    /// The accumulator after `m` is played in `pos` (`pos` is the position before the move).
    pub fn after_move(&self, net: &Network, pos: &Position, m: Move) -> Accumulator {
        let mut acc = *self;
        let from = m.from();
        let to = m.to();
        let piece = pos
            .piece_at(from)
            .expect("a move starts on an occupied square");
        let us = piece.color;
        acc.sub(net, piece, from);
        if m.is_en_passant() {
            let victim = Square::new(to.file(), from.rank());
            acc.sub(net, Piece::new(us.flip(), PieceType::Pawn), victim);
        } else if m.is_capture() {
            let captured = pos.piece_at(to).expect("a capture has a victim");
            acc.sub(net, captured, to);
        }
        let placed = match m.promotion_piece() {
            Some(pt) => Piece::new(us, pt),
            None => piece,
        };
        acc.add(net, placed, to);
        if m.is_castle() {
            let rank = from.rank();
            let (rook_from, rook_to) = if to.file() == 6 {
                (Square::new(7, rank), Square::new(5, rank))
            } else {
                (Square::new(0, rank), Square::new(3, rank))
            };
            let rook = Piece::new(us, PieceType::Rook);
            acc.sub(net, rook, rook_from);
            acc.add(net, rook, rook_to);
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cb_core::rng::SplitMix64;
    use cb_core::testpos::TEST_FENS;

    /// A valid network file with random weights (no trained weights ship with the engine).
    fn random_net_bytes(seed: u64) -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        let mut small = |range: u64| (rng.below(2 * range + 1) as i64 - range as i64) as i16;
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for v in [VERSION, HIDDEN as u32, QA as u32, QB as u32, SCALE as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..NUM_FEATURES * HIDDEN + HIDDEN {
            out.extend_from_slice(&small(60).to_le_bytes());
        }
        for _ in 0..2 * HIDDEN {
            out.extend_from_slice(&small(127).to_le_bytes());
        }
        out.extend_from_slice(&123i32.to_le_bytes());
        out
    }

    /// Checks a trained network against reference evaluations computed by its trainer, e.g.
    /// `CB_NET=my.nnue CB_VECTORS=my.vectors.json cargo test -p cb-nnue -- --ignored external_net`.
    /// The vectors file is `[{"fen": "...", "eval": N}, ...]`.
    #[test]
    #[ignore = "needs CB_NET and CB_VECTORS"]
    fn external_net_reproduces_its_vectors() {
        let net_path = std::env::var("CB_NET").expect("set CB_NET");
        let vectors_path = std::env::var("CB_VECTORS").expect("set CB_VECTORS");
        let net = Network::load(std::path::Path::new(&net_path)).unwrap();
        let vs = parse_vectors(&std::fs::read_to_string(vectors_path).unwrap());
        assert!(!vs.is_empty());
        for (fen, expected) in &vs {
            let pos = Position::from_fen(fen).unwrap();
            let acc = Accumulator::refresh(&net, &pos);
            assert_eq!(net.evaluate(&acc, pos.side_to_move), *expected, "{fen}");
        }
        println!("{} vectors exact for {net_path}", vs.len());
    }

    /// Minimal reader for the vectors file: `[{"fen": "...", "eval": N}, ...]`.
    fn parse_vectors(text: &str) -> Vec<(String, i32)> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(i) = rest.find("\"fen\": \"") {
            rest = &rest[i + 8..];
            let end = rest.find('"').unwrap();
            let fen = rest[..end].to_string();
            let j = rest.find("\"eval\": ").unwrap();
            rest = &rest[j + 8..];
            let num_end = rest
                .find(|c: char| !(c == '-' || c.is_ascii_digit()))
                .unwrap();
            out.push((fen, rest[..num_end].parse().unwrap()));
            rest = &rest[num_end..];
        }
        out
    }

    #[test]
    fn feature_indices_match_the_spec() {
        let king = Piece::new(Color::White, PieceType::King);
        let e1: Square = "e1".parse().unwrap();
        assert_eq!(feature_index(Color::White, king, e1), 324);
        assert_eq!(feature_index(Color::Black, king, e1), 764);
    }

    #[test]
    fn rejects_bad_files() {
        assert!(matches!(
            Network::from_bytes(b"nope"),
            Err(NetError::BadMagic)
        ));
        let bytes = random_net_bytes(1);
        assert!(Network::from_bytes(&bytes).is_ok());
        let mut short = bytes.clone();
        short.pop();
        assert!(matches!(
            Network::from_bytes(&short),
            Err(NetError::BadSize { .. })
        ));
        let mut other_size = bytes;
        other_size[8] = 128;
        other_size[9] = 0;
        assert!(matches!(
            Network::from_bytes(&other_size),
            Err(NetError::BadHeader(_))
        ));
    }

    /// The same position seen with colours swapped (board mirrored, side to move flipped)
    /// must evaluate identically: both perspectives share one feature transformer.
    #[test]
    fn evaluation_is_colour_symmetric() {
        let net = Network::from_bytes(&random_net_bytes(5)).unwrap();
        let pairs = [
            (
                "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3",
            ),
            (
                "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
                "8/4p3/4k3/8/8/4K3/8/8 b - - 0 1",
            ),
        ];
        for (a, b) in pairs {
            let (pa, pb) = (
                Position::from_fen(a).unwrap(),
                Position::from_fen(b).unwrap(),
            );
            let ea = net.evaluate(&Accumulator::refresh(&net, &pa), pa.side_to_move);
            let eb = net.evaluate(&Accumulator::refresh(&net, &pb), pb.side_to_move);
            assert_eq!(ea, eb, "{a} vs {b}");
        }
    }

    #[test]
    fn incremental_updates_equal_a_refresh() {
        let net = Network::from_bytes(&random_net_bytes(9)).unwrap();
        let mut rng = SplitMix64::new(9);
        let mut checked = 0;
        for game in 0..300 {
            let mut pos = Position::from_fen(TEST_FENS[game % TEST_FENS.len()]).unwrap();
            let mut acc = Accumulator::refresh(&net, &pos);
            for _ in 0..120 {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let m = moves[rng.below(moves.len() as u64) as usize];
                acc = acc.after_move(&net, &pos, m);
                pos.make_move(m);
                assert_eq!(acc, Accumulator::refresh(&net, &pos), "{}", pos.to_fen());
                checked += 1;
            }
        }
        assert!(checked > 10_000);
    }
}
