//! The chessbot engine: speaks the UCI protocol on stdin/stdout.

mod bench;

use cb_core::notation::{move_to_uci, parse_uci};
use cb_core::{Color, Position};
use cb_nnue::Network;
use cb_search::search::MAX_DEPTH;
use cb_search::time;
use cb_search::{mate_in_moves, SearchInfo, SearchLimits, Searcher};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const NAME: &str = "chessbot";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_HASH_MB: usize = 64;
const DEFAULT_MOVE_OVERHEAD_MS: u64 = 200;

/// Writes one protocol line to stdout and flushes it.
fn send(line: &str) {
    let out = io::stdout();
    let mut out = out.lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// The parameters of a `go` command.
#[derive(Default, Debug, PartialEq, Eq)]
struct GoParams {
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: Option<u64>,
    binc: Option<u64>,
    movestogo: Option<u32>,
    depth: Option<u32>,
    nodes: Option<u64>,
    movetime: Option<u64>,
    infinite: bool,
}

impl GoParams {
    fn parse(args: &[&str]) -> GoParams {
        let mut p = GoParams::default();
        let mut i = 0;
        while i < args.len() {
            let value = args.get(i + 1).and_then(|v| v.parse::<u64>().ok());
            match args[i] {
                "wtime" => p.wtime = value,
                "btime" => p.btime = value,
                "winc" => p.winc = value,
                "binc" => p.binc = value,
                "movestogo" => p.movestogo = value.map(|v| v as u32),
                "depth" => p.depth = value.map(|v| v as u32),
                "nodes" => p.nodes = value,
                "movetime" => p.movetime = value,
                "infinite" => {
                    p.infinite = true;
                    i += 1;
                    continue;
                }
                _ => {
                    i += 1;
                    continue;
                }
            }
            i += 2;
        }
        p
    }

    fn to_limits(&self, side: Color, move_number: u32, overhead: u64) -> SearchLimits {
        let mut limits = SearchLimits::default();
        if let Some(d) = self.depth {
            limits.max_depth = d.clamp(1, MAX_DEPTH);
        }
        if let Some(n) = self.nodes {
            limits.max_nodes = n.max(1);
        }
        let (clock, inc) = match side {
            Color::White => (self.wtime, self.winc),
            Color::Black => (self.btime, self.binc),
        };
        let mut timed = false;
        if let Some(mt) = self.movetime {
            let b = time::movetime(mt, overhead);
            limits.soft_time = Some(Duration::from_millis(b.soft_ms));
            limits.hard_time = Some(Duration::from_millis(b.hard_ms));
            timed = true;
        } else if let Some(left) = clock {
            let b = time::allocate(
                left,
                inc.unwrap_or(0),
                self.movestogo,
                overhead,
                move_number,
            );
            limits.soft_time = Some(Duration::from_millis(b.soft_ms));
            limits.hard_time = Some(Duration::from_millis(b.hard_ms));
            timed = true;
        }
        // A bare `go`, or `go infinite`, searches until told to stop.
        let limited = timed || self.depth.is_some() || self.nodes.is_some();
        limits.infinite = self.infinite || !limited;
        limits
    }
}

fn format_info(info: &SearchInfo) -> String {
    let score = match mate_in_moves(info.score) {
        Some(n) => format!("mate {n}"),
        None => format!("cp {}", info.score),
    };
    let pv: Vec<String> = info.pv.iter().map(|&m| move_to_uci(m)).collect();
    format!(
        "info depth {} seldepth {} score {} nodes {} nps {} time {} hashfull {} pv {}",
        info.depth,
        info.seldepth,
        score,
        info.nodes,
        info.nps,
        info.time_ms,
        info.hashfull,
        pv.join(" ")
    )
}

struct Engine {
    pos: Position,
    /// Hashes of the positions before `pos` in the game, for repetition detection.
    history: Vec<u64>,
    searcher: Arc<Mutex<Searcher>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    last_go_infinite: bool,
    move_overhead: u64,
    /// The loaded network (`EvalFile`), or `None` for the hand-written evaluation.
    network: Option<Arc<Network>>,
}

/// `EvalFile` value for the hand-written evaluation. No network ships with the engine; train
/// one in the format described in the README and load it with `EvalFile`.
const PST: &str = "pst";

/// Resolves an `EvalFile` value: `pst` (or empty) = hand-written evaluation, anything else =
/// a network file.
fn resolve_eval_file(value: &str) -> Result<Option<Arc<Network>>, String> {
    let v = value.trim();
    if v.is_empty() || v == "<empty>" || v.eq_ignore_ascii_case(PST) {
        Ok(None)
    } else {
        Network::load(Path::new(v))
            .map(|n| Some(Arc::new(n)))
            .map_err(|e| format!("EvalFile {v}: {e}"))
    }
}

impl Engine {
    fn new() -> Engine {
        let mut searcher = Searcher::new(DEFAULT_HASH_MB);
        let network = None;
        searcher.set_network(network.clone());
        let stop = searcher.stop_flag();
        Engine {
            pos: Position::startpos(),
            history: Vec::new(),
            searcher: Arc::new(Mutex::new(searcher)),
            stop,
            worker: None,
            last_go_infinite: false,
            move_overhead: DEFAULT_MOVE_OVERHEAD_MS,
            network,
        }
    }

    /// `EvalFile`: `pst` (default, the hand-written evaluation) or a path to a network file.
    fn set_eval_file(&mut self, value: &str) {
        self.finish_worker();
        match resolve_eval_file(value) {
            Ok(net) => {
                let what = match &net {
                    Some(_) => format!("network {}", value.trim()),
                    None => "the hand-written evaluation".to_string(),
                };
                send(&format!("info string using {what}"));
                self.network = net;
            }
            Err(e) => {
                send(&format!("info string {e}"));
                return;
            }
        }
        self.searcher
            .lock()
            .unwrap()
            .set_network(self.network.clone());
    }

    /// Stops a running search (if any) and waits for it to finish.
    fn finish_worker(&mut self) {
        if let Some(handle) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
    }

    /// Handles one input line. Returns false when the engine should exit.
    fn handle(&mut self, line: &str) -> bool {
        // Some shells put a UTF-8 byte-order mark in front of the first line they pipe in.
        let line = line.trim_start_matches('\u{feff}');
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some((&command, args)) = tokens.split_first() else {
            return true;
        };
        match command {
            "uci" => {
                send(&format!("id name {NAME} {VERSION}"));
                send("id author rust-chess-engine authors");
                send(&format!(
                    "option name Hash type spin default {DEFAULT_HASH_MB} min 1 max 16384"
                ));
                send("option name Threads type spin default 1 min 1 max 64");
                send(&format!(
                    "option name MoveOverhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min 0 max 5000"
                ));
                send("option name EvalFile type string default pst");
                send("uciok");
            }
            "isready" => send("readyok"),
            "ucinewgame" => {
                self.finish_worker();
                self.searcher.lock().unwrap().clear();
                self.pos = Position::startpos();
                self.history.clear();
            }
            "position" => self.set_position(args),
            "go" => self.go(args),
            "stop" => self.stop.store(true, Ordering::Relaxed),
            "setoption" => self.set_option(args),
            "bench" => {
                self.finish_worker();
                let depth = args.first().and_then(|d| d.parse().ok());
                run_bench(depth, self.network.clone());
            }
            "quit" => {
                self.finish_worker();
                return false;
            }
            _ => {} // unknown commands are ignored, as the protocol asks
        }
        true
    }

    fn set_position(&mut self, args: &[&str]) {
        let moves_at = args.iter().position(|&t| t == "moves");
        let mut pos = match args.first() {
            Some(&"startpos") => Position::startpos(),
            Some(&"fen") => {
                let end = moves_at.unwrap_or(args.len());
                match Position::from_fen(&args[1..end].join(" ")) {
                    Ok(p) => p,
                    Err(e) => {
                        send(&format!("info string bad FEN: {e}"));
                        return;
                    }
                }
            }
            _ => return,
        };
        let mut history = Vec::new();
        if let Some(at) = moves_at {
            for token in &args[at + 1..] {
                match parse_uci(&pos, token) {
                    Ok(m) => {
                        history.push(pos.hash);
                        pos.make_move(m);
                    }
                    Err(e) => {
                        send(&format!("info string {e}"));
                        break;
                    }
                }
            }
        }
        self.pos = pos;
        self.history = history;
    }

    fn go(&mut self, args: &[&str]) {
        self.finish_worker();
        self.stop.store(false, Ordering::Relaxed);
        let params = GoParams::parse(args);
        let limits = params.to_limits(
            self.pos.side_to_move,
            self.pos.fullmove_number,
            self.move_overhead,
        );
        self.last_go_infinite = limits.infinite;
        let pos = self.pos.clone();
        let history = self.history.clone();
        let searcher = Arc::clone(&self.searcher);
        self.worker = Some(thread::spawn(move || {
            let mut searcher = searcher.lock().unwrap();
            let result = searcher.search(&pos, &history, limits, &mut |info| {
                send(&format_info(info));
            });
            let best = if result.best_move.is_null() {
                "0000".to_string()
            } else {
                move_to_uci(result.best_move)
            };
            send(&format!("bestmove {best}"));
        }));
    }

    fn set_option(&mut self, args: &[&str]) {
        // setoption name <Name with spaces> [value <Value>]
        let Some(name_at) = args.iter().position(|&t| t == "name") else {
            return;
        };
        let value_at = args.iter().position(|&t| t == "value");
        let name_end = value_at.unwrap_or(args.len());
        let name = args[name_at + 1..name_end].join(" ").to_lowercase();
        let value = value_at
            .map(|v| args[v + 1..].join(" "))
            .unwrap_or_default();
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.finish_worker();
                    self.searcher.lock().unwrap().set_hash(mb.clamp(1, 16_384));
                }
            }
            "moveoverhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.move_overhead = ms.min(5_000);
                }
            }
            "threads" => {
                if let Ok(n) = value.parse::<usize>() {
                    self.finish_worker();
                    self.searcher.lock().unwrap().set_threads(n.clamp(1, 64));
                }
            }
            "evalfile" => self.set_eval_file(&value),
            _ => {}
        }
    }
}

/// Runs the benchmark and prints `Bench: <nodes> nodes <nps> nps (eval: ...)`.
fn run_bench(depth: Option<u32>, net: Option<Arc<Network>>) {
    let eval = if net.is_some() { "nnue" } else { "pst" };
    let depth = depth.unwrap_or(bench::DEFAULT_DEPTH).clamp(1, MAX_DEPTH);
    let (nodes, nps) = bench::run(depth, net);
    send(&format!("Bench: {nodes} nodes {nps} nps (eval: {eval})"));
}

fn main() {
    // `chessbot bench [depth]` runs the benchmark from the command line and exits.
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("bench") {
        // Optional third argument: `pst` (the default) or a network file.
        let net = match resolve_eval_file(args.get(2).map_or("", String::as_str)) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        run_bench(args.get(1).and_then(|d| d.parse().ok()), net);
        return;
    }

    let (tx, rx) = mpsc::channel::<String>();
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(l) => {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let mut engine = Engine::new();
    while let Ok(line) = rx.recv() {
        if !engine.handle(&line) {
            return;
        }
    }
    // Input closed. Let a bounded search finish and print its bestmove; stop an infinite one.
    if engine.last_go_infinite {
        engine.stop.store(true, Ordering::Relaxed);
    }
    if let Some(handle) = engine.worker.take() {
        let _ = handle.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_parameters_are_parsed() {
        let p = GoParams::parse(&[
            "wtime",
            "60000",
            "btime",
            "59000",
            "winc",
            "1000",
            "binc",
            "500",
            "movestogo",
            "20",
        ]);
        assert_eq!(p.wtime, Some(60_000));
        assert_eq!(p.btime, Some(59_000));
        assert_eq!(p.winc, Some(1_000));
        assert_eq!(p.binc, Some(500));
        assert_eq!(p.movestogo, Some(20));
        let p = GoParams::parse(&["depth", "6", "nodes", "1000", "movetime", "250", "infinite"]);
        assert_eq!(
            (p.depth, p.nodes, p.movetime, p.infinite),
            (Some(6), Some(1000), Some(250), true)
        );
        // Garbage values are ignored rather than crashing.
        let p = GoParams::parse(&["wtime", "soon", "depth"]);
        assert_eq!(p, GoParams::default());
    }

    #[test]
    fn limits_follow_the_side_to_move() {
        let p = GoParams::parse(&["wtime", "60000", "btime", "10000", "winc", "0", "binc", "0"]);
        let white = p.to_limits(Color::White, 1, 200);
        let black = p.to_limits(Color::Black, 1, 200);
        assert!(white.soft_time.unwrap() > black.soft_time.unwrap());
        assert!(!white.infinite);
        assert!(white.hard_time.unwrap() >= white.soft_time.unwrap());
    }

    #[test]
    fn bare_go_is_infinite_and_depth_is_not() {
        assert!(GoParams::parse(&[]).to_limits(Color::White, 1, 0).infinite);
        assert!(
            GoParams::parse(&["infinite"])
                .to_limits(Color::White, 1, 0)
                .infinite
        );
        let l = GoParams::parse(&["depth", "5"]).to_limits(Color::White, 1, 0);
        assert!(!l.infinite);
        assert_eq!(l.max_depth, 5);
    }
}
