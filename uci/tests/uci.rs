//! Integration tests: drive the real `chessbot` binary over stdin/stdout.

use cb_core::notation::parse_uci;
use cb_core::Position;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start() -> Engine {
        let mut child = Command::new(env!("CARGO_BIN_EXE_chessbot"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("failed to start chessbot");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Engine {
            child,
            stdin,
            lines,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Reads lines until one starts with `prefix`; returns all lines read, the match last.
    fn read_until(&self, prefix: &str, timeout: Duration) -> Vec<String> {
        let deadline = Instant::now() + timeout;
        let mut out = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    let done = line.starts_with(prefix);
                    out.push(line);
                    if done {
                        return out;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for {prefix:?}; got {out:?}")
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("engine exited while waiting for {prefix:?}; got {out:?}")
                }
            }
        }
    }

    /// Sends `isready` and waits for `readyok`, so earlier commands are known to be handled.
    fn sync(&mut self) {
        self.send("isready");
        self.read_until("readyok", Duration::from_secs(10));
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        std::thread::sleep(Duration::from_millis(50));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn bestmove(lines: &[String]) -> String {
    lines
        .last()
        .and_then(|l| l.strip_prefix("bestmove "))
        .map(|rest| rest.split_whitespace().next().unwrap().to_string())
        .expect("no bestmove line")
}

#[test]
fn handshake_and_a_depth_limited_search() {
    let mut e = Engine::start();
    e.send("uci");
    let lines = e.read_until("uciok", Duration::from_secs(10));
    assert!(lines.iter().any(|l| l.starts_with("id name chessbot")));
    assert!(lines.iter().any(|l| l.contains("option name Hash")));
    assert!(lines.iter().any(|l| l.contains("option name MoveOverhead")));
    e.sync();

    e.send("position startpos moves e2e4");
    e.send("go depth 6");
    let lines = e.read_until("bestmove", Duration::from_secs(60));
    let mut pos = Position::startpos();
    let m = parse_uci(&pos, "e2e4").unwrap();
    pos.make_move(m);
    let best = bestmove(&lines);
    assert!(parse_uci(&pos, &best).is_ok(), "illegal bestmove {best}");
    assert!(
        lines.iter().any(|l| l.starts_with("info depth 6 ")),
        "{lines:?}"
    );
    assert!(lines.iter().any(|l| l.contains(" score cp ")));
}

#[test]
fn position_from_fen_and_mate_score() {
    let mut e = Engine::start();
    e.send("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    e.send("go depth 4");
    let lines = e.read_until("bestmove", Duration::from_secs(30));
    assert_eq!(bestmove(&lines), "d1d8");
    assert!(
        lines.iter().any(|l| l.contains("score mate 1")),
        "{lines:?}"
    );
}

#[test]
fn stop_ends_an_infinite_search_quickly() {
    let mut e = Engine::start();
    e.sync();
    e.send("position startpos");
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(500));
    let stopped_at = Instant::now();
    e.send("stop");
    let lines = e.read_until("bestmove", Duration::from_secs(5));
    let took = stopped_at.elapsed();
    assert!(took < Duration::from_millis(100), "stop took {took:?}");
    assert!(parse_uci(&Position::startpos(), &bestmove(&lines)).is_ok());
}

#[test]
fn isready_is_answered_during_a_search() {
    let mut e = Engine::start();
    e.sync();
    e.send("position startpos");
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(200));
    let asked = Instant::now();
    e.send("isready");
    e.read_until("readyok", Duration::from_secs(2));
    assert!(asked.elapsed() < Duration::from_millis(100));
    e.send("stop");
    e.read_until("bestmove", Duration::from_secs(5));
}

#[test]
fn options_and_new_game_are_accepted() {
    let mut e = Engine::start();
    e.send("setoption name Hash value 16");
    e.send("setoption name Threads value 1");
    e.send("setoption name MoveOverhead value 50");
    e.send("ucinewgame");
    e.sync();
    e.send("position startpos moves e2e4 e7e5 g1f3");
    e.send("go movetime 300");
    let started = Instant::now();
    let lines = e.read_until("bestmove", Duration::from_secs(5));
    // movetime 300 with 50 ms overhead: about 250 ms, certainly under 400.
    assert!(
        started.elapsed() < Duration::from_millis(400),
        "{:?}",
        started.elapsed()
    );
    assert!(!bestmove(&lines).is_empty());
}

#[test]
fn illegal_moves_in_position_do_not_crash() {
    let mut e = Engine::start();
    e.send("position startpos moves e2e5");
    e.send("go depth 3");
    let lines = e.read_until("bestmove", Duration::from_secs(10));
    assert!(
        lines.iter().any(|l| l.starts_with("info string")),
        "{lines:?}"
    );
    assert!(!bestmove(&lines).is_empty());
}

/// Node count of the last `info ... nodes N` line.
fn last_nodes(lines: &[String]) -> u64 {
    lines
        .iter()
        .rev()
        .find_map(|l| {
            let mut words = l.split_whitespace();
            words.find(|&w| w == "nodes")?;
            words.next()?.parse().ok()
        })
        .expect("no info line with nodes")
}

fn engine_with_threads(threads: u32) -> Engine {
    let mut e = Engine::start();
    e.send("uci");
    e.read_until("uciok", Duration::from_secs(10));
    e.send(&format!("setoption name Threads value {threads}"));
    e.sync();
    e
}

#[test]
fn four_threads_give_exactly_one_legal_bestmove() {
    let mut e = engine_with_threads(4);
    e.send("position startpos moves d2d4");
    e.send("go depth 10");
    let lines = e.read_until("bestmove", Duration::from_secs(60));
    let mut pos = Position::startpos();
    let m = parse_uci(&pos, "d2d4").unwrap();
    pos.make_move(m);
    assert!(parse_uci(&pos, &bestmove(&lines)).is_ok(), "{lines:?}");
    // Nothing else (a second bestmove from a helper) may follow.
    e.send("isready");
    let after = e.read_until("readyok", Duration::from_secs(10));
    assert!(
        !after.iter().any(|l| l.starts_with("bestmove")),
        "{after:?}"
    );
}

#[test]
fn four_threads_stop_quickly() {
    let mut e = engine_with_threads(4);
    e.send("position startpos");
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(300));
    let t0 = Instant::now();
    e.send("stop");
    let lines = e.read_until("bestmove", Duration::from_secs(5));
    let took = t0.elapsed();
    assert!(took < Duration::from_millis(100), "stop took {took:?}");
    assert!(parse_uci(&Position::startpos(), &bestmove(&lines)).is_ok());
}

#[test]
fn four_threads_search_more_nodes_than_one() {
    let nodes = |threads| {
        let mut e = engine_with_threads(threads);
        e.send("position startpos");
        e.send("go movetime 1000");
        last_nodes(&e.read_until("bestmove", Duration::from_secs(10)))
    };
    let (one, four) = (nodes(1), nodes(4));
    eprintln!("nodes in 1 s: 1 thread {one}, 4 threads {four}");
    assert!(four > one, "1 thread {one}, 4 threads {four}");
}

/// Plays the engine against itself with a real clock (two processes, each with its own clock
/// that loses the real time it used plus `lag_ms` of simulated network lag per move, as on
/// online play), and returns the lowest clock value seen after a move. The engines run with the
/// `MoveOverhead` used for online play.
fn timed_selfplay(base_ms: u64, inc_ms: u64, moves_each: usize, lag_ms: u64) -> u64 {
    let mut engines = [Engine::start(), Engine::start()];
    for e in engines.iter_mut() {
        e.send("setoption name Hash value 16");
        e.send("setoption name MoveOverhead value 200");
        e.send("ucinewgame");
        e.sync();
    }
    // With a zero base time (0+1) the first move is played on the increment alone.
    let start_clock = base_ms.max(inc_ms);
    let mut clock = [start_clock; 2];
    let mut min_left = u64::MAX;
    let mut pos = Position::startpos();
    let mut moves: Vec<String> = Vec::new();
    for ply in 0..moves_each * 2 {
        let side = ply % 2;
        let e = &mut engines[side];
        let position = if moves.is_empty() {
            "position startpos".to_string()
        } else {
            format!("position startpos moves {}", moves.join(" "))
        };
        e.send(&position);
        let (w, b) = (clock[0], clock[1]);
        let t0 = Instant::now();
        e.send(&format!(
            "go wtime {w} btime {b} winc {inc_ms} binc {inc_ms}"
        ));
        let lines = e.read_until("bestmove", Duration::from_secs(120));
        let used = t0.elapsed().as_millis() as u64 + lag_ms;
        assert!(
            used < clock[side],
            "side {side} flagged on ply {ply}: used {used} ms of {} ms",
            clock[side]
        );
        clock[side] -= used;
        min_left = min_left.min(clock[side]);
        clock[side] += inc_ms;
        let best = bestmove(&lines);
        if best == "0000" {
            break; // game over
        }
        let m = parse_uci(&pos, &best)
            .unwrap_or_else(|_| panic!("illegal move {best} from {}", pos.to_fen()));
        pos.make_move(m);
        moves.push(best);
        if pos.legal_moves().is_empty() {
            break;
        }
    }
    eprintln!(
        "{}+{} ({} ms start, {} ms lag): {} plies, lowest clock after a move: {} ms",
        base_ms / 1000,
        inc_ms / 1000,
        start_clock,
        lag_ms,
        moves.len(),
        min_left
    );
    min_left
}

/// Typical online-server lag (100-120 ms a move), plus some margin.
const ONLINE_LAG_MS: u64 = 150;

#[test]
#[ignore = "slow (minutes): cargo test --release -p cb-uci -- --ignored --nocapture"]
fn never_flags_at_one_minute_no_increment() {
    assert!(timed_selfplay(60_000, 0, 100, ONLINE_LAG_MS) > 0);
}

#[test]
#[ignore = "slow (minutes): cargo test --release -p cb-uci -- --ignored --nocapture"]
fn never_flags_at_thirty_seconds_no_increment() {
    assert!(timed_selfplay(30_000, 0, 100, ONLINE_LAG_MS) > 0);
}

#[test]
#[ignore = "slow (minutes): cargo test --release -p cb-uci -- --ignored --nocapture"]
fn never_flags_at_zero_plus_one() {
    assert!(timed_selfplay(0, 1_000, 100, ONLINE_LAG_MS) > 0);
}
