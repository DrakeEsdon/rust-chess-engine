//! Perft against published node counts. Rows up to 5M nodes run in a normal `cargo test`;
//! bigger ones are `#[ignore]` and run with `cargo test --release -- --ignored`.

use cb_core::perft::perft;
use cb_core::testpos::{PERFT_REFERENCE, TEST_FENS};
use cb_core::Position;

const SHALLOW_LIMIT: u64 = 5_000_000;

fn check_rows(shallow: bool) {
    for (fen, rows) in PERFT_REFERENCE {
        for &(depth, expected) in rows {
            if (expected <= SHALLOW_LIMIT) != shallow {
                continue;
            }
            let mut pos = Position::from_fen(fen).unwrap();
            let got = perft(&mut pos, depth);
            assert_eq!(got, expected, "perft({depth}) of {fen}");
            assert_eq!(pos.to_fen(), fen, "perft must leave the position unchanged");
        }
    }
}

#[test]
fn reference_table_matches_test_fens() {
    for (i, (fen, _)) in PERFT_REFERENCE.iter().enumerate() {
        assert_eq!(*fen, TEST_FENS[i]);
    }
}

#[test]
fn perft_shallow_rows() {
    check_rows(true);
}

#[test]
#[ignore = "slow: run with `cargo test --release -- --ignored`"]
fn perft_deep_rows() {
    check_rows(false);
}
