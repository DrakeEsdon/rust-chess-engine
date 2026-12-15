//! Time management: how long to think for one move.
//!
//! The numbers are in milliseconds. `overhead` is the safety margin for network and process
//! lag (UCI option `MoveOverhead`).

/// How long to think: a soft limit (do not start another iteration after it) and a hard
/// limit (abort the search).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TimeBudget {
    pub soft_ms: u64,
    pub hard_ms: u64,
}

/// Never think for less than this, even in a time scramble.
const MIN_MS: u64 = 5;

/// Moves of lag kept back for the final scramble, when we already move as fast as we can.
/// Every move costs network lag on top of thinking time (about 120 ms on an online server); ignoring it
/// flagged a ½+0 game. Earlier this reserve covered 40 moves (8 s at 200 ms), which left the
/// engine thinking 11 ms a move with 8.5 s on the clock and cost a won 1+0 endgame (wKxEntIt).
/// Each move's own lag is now paid from that move's share instead (see `allocate`).
const SCRAMBLE_LAG_MOVES: u64 = 10;

/// In sudden death, plan as if the game lasts this many moves, so the clock is spread over the
/// whole game instead of a fixed 1/25 of what is left, which spent half of a 1+0 clock by
/// move 15 and reached the endgame with nothing.
const EXPECTED_GAME_MOVES: u32 = 80;

/// Never plan for fewer moves than this: long games still have to be finished.
const MIN_MOVES_LEFT: u32 = 25;

/// Budget for a move when playing with a clock.
///
/// * `time_left` / `increment`: our remaining clock time and per-move increment.
/// * `moves_to_go`: moves until the next time control, if the GUI says so.
/// * `move_number`: the full-move number of the position (1 at the start of the game).
pub fn allocate(
    time_left: u64,
    increment: u64,
    moves_to_go: Option<u32>,
    overhead: u64,
    move_number: u32,
) -> TimeBudget {
    let unpaid_lag = overhead.saturating_sub(increment);
    let reserve = overhead + unpaid_lag * SCRAMBLE_LAG_MOVES;
    let usable = time_left.saturating_sub(reserve).max(1);
    let mut soft = match moves_to_go {
        Some(n) => usable / (u64::from(n) + 1),
        None => {
            let moves_left = EXPECTED_GAME_MOVES
                .saturating_sub(move_number)
                .max(MIN_MOVES_LEFT);
            // The share of a move covers its lag too, so think for the share minus the lag.
            (usable / u64::from(moves_left) + increment * 3 / 4).saturating_sub(unpaid_lag)
        }
    };
    // The hard limit allows a longer think for a difficult move, but never more than 40% of
    // the time we have.
    let hard = (soft * 3).min(usable * 2 / 5);
    soft = soft.min(hard);
    TimeBudget {
        soft_ms: soft.max(MIN_MS),
        hard_ms: hard.max(MIN_MS),
    }
}

/// Budget for `go movetime M`: use exactly that long, less the overhead.
pub fn movetime(move_time: u64, overhead: u64) -> TimeBudget {
    let t = move_time.saturating_sub(overhead).max(1).max(MIN_MS);
    TimeBudget {
        soft_ms: t,
        hard_ms: t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sudden_death_spreads_the_clock_over_the_expected_game() {
        // 1+0 at move 1: 10 moves of lag kept back, 79 moves planned, this move's lag paid
        // from its share: (60000 - 200 - 10 * 200) / 79 - 200 = 731 - 200.
        let b = allocate(60_000, 0, None, 200, 1);
        assert_eq!(b.soft_ms, 531);
        assert_eq!(b.hard_ms, 531 * 3);
        // A 2 s increment pays for the lag, so only one overhead is kept back:
        // (60000 - 200) / 79 + 2000 * 3 / 4 = 756 + 1500.
        let b = allocate(60_000, 2_000, None, 200, 1);
        assert_eq!(b.soft_ms, 756 + 1_500);
    }

    #[test]
    fn later_moves_get_a_bigger_share_of_the_same_clock() {
        let opening = allocate(30_000, 0, None, 200, 1);
        let endgame = allocate(30_000, 0, None, 200, 60);
        assert!(
            endgame.soft_ms > opening.soft_ms * 2,
            "{opening:?} {endgame:?}"
        );
        // Past the expected length the plan stops shrinking: 25 moves left at the least.
        assert_eq!(
            allocate(30_000, 0, None, 200, 70),
            allocate(30_000, 0, None, 200, 150)
        );
    }

    #[test]
    fn wkxentit_endgame_still_gets_real_thinking_time() {
        // Move 56 of wKxEntIt with 8.48 s left: the old 40-move reserve gave 11 ms.
        let b = allocate(8_480, 0, None, 200, 56);
        assert!(b.soft_ms >= 50, "{b:?}");
    }

    #[test]
    fn sudden_death_keeps_the_lag_of_a_scramble_in_reserve() {
        // Below the scramble reserve we move as fast as we can.
        assert_eq!(allocate(2_000, 0, None, 200, 60).soft_ms, MIN_MS);
        // An increment that covers part of the lag shrinks the reserve and the lag per move.
        let partly_paid = allocate(30_000, 100, None, 200, 30);
        let unpaid = allocate(30_000, 0, None, 200, 30);
        assert!(partly_paid.soft_ms > unpaid.soft_ms);
    }

    #[test]
    fn hard_limit_never_exceeds_forty_percent_of_the_clock() {
        for time in [100, 500, 1_000, 5_000, 60_000, 600_000] {
            for inc in [0, 100, 1_000, 5_000] {
                for move_number in [1, 40, 100] {
                    let b = allocate(time, inc, None, 200, move_number);
                    let usable = time.saturating_sub(200).max(1);
                    assert!(b.soft_ms <= b.hard_ms, "{time}+{inc}: {b:?}");
                    assert!(
                        b.hard_ms <= (usable * 2 / 5).max(MIN_MS),
                        "{time}+{inc}: {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn moves_to_go_divides_the_clock() {
        let b = allocate(40_000, 0, Some(9), 0, 1);
        assert_eq!(b.soft_ms, 4_000);
    }

    #[test]
    fn scramble_still_gets_the_minimum() {
        let b = allocate(50, 0, None, 200, 1);
        assert_eq!(
            b,
            TimeBudget {
                soft_ms: MIN_MS,
                hard_ms: MIN_MS
            }
        );
        let b = allocate(0, 0, None, 0, 1);
        assert!(b.soft_ms >= MIN_MS && b.hard_ms >= b.soft_ms);
    }

    #[test]
    fn movetime_subtracts_overhead() {
        assert_eq!(
            movetime(1_000, 200),
            TimeBudget {
                soft_ms: 800,
                hard_ms: 800
            }
        );
        assert_eq!(movetime(100, 200).soft_ms, MIN_MS);
    }
}
