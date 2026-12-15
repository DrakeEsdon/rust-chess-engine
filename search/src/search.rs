//! Alpha-beta search with iterative deepening, principal variation search, quiescence search,
//! null-move pruning, late move reductions and a transposition table shared by all threads
//! (Lazy SMP).

use crate::eval::evaluate;
use crate::ordering::Heuristics;
use crate::tt::{Bound, TranspositionTable};
use cb_core::{generate_captures, Color, Move, MoveList, PieceType, Position};
use cb_nnue::{Accumulator, Network};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Mate score: a mate delivered at ply `p` scores `MATE - p`.
pub const MATE: i32 = 32_000;
pub const INFINITY: i32 = 32_001;
/// Deepest ply the search will reach.
pub const MAX_PLY: usize = 128;
/// Scores at or beyond this magnitude are mate scores.
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32;
pub const MAX_DEPTH: u32 = 64;

pub fn is_mate_score(score: i32) -> bool {
    score.abs() >= MATE_BOUND
}

/// For a mate score, the number of full moves until mate (negative: we are being mated).
pub fn mate_in_moves(score: i32) -> Option<i32> {
    if !is_mate_score(score) {
        return None;
    }
    let plies = MATE - score.abs();
    let moves = (plies + 1) / 2;
    Some(if score > 0 { moves } else { -moves })
}

/// When to stop searching.
#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub max_depth: u32,
    pub max_nodes: u64,
    /// Do not start a new iteration after this much time.
    pub soft_time: Option<Duration>,
    /// Abort the search after this much time.
    pub hard_time: Option<Duration>,
    /// Ignore the time limits (only depth, nodes and the stop flag apply).
    pub infinite: bool,
}

impl Default for SearchLimits {
    fn default() -> SearchLimits {
        SearchLimits {
            max_depth: MAX_DEPTH,
            max_nodes: u64::MAX,
            soft_time: None,
            hard_time: None,
            infinite: false,
        }
    }
}

impl SearchLimits {
    pub fn depth(depth: u32) -> SearchLimits {
        SearchLimits {
            max_depth: depth.min(MAX_DEPTH),
            ..SearchLimits::default()
        }
    }

    /// Search for a fixed time.
    pub fn movetime(ms: u64) -> SearchLimits {
        let t = Duration::from_millis(ms);
        SearchLimits {
            soft_time: Some(t),
            hard_time: Some(t),
            ..SearchLimits::default()
        }
    }
}

/// Reported after every completed iteration.
#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub score: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    /// `Move::NULL` only when the position has no legal move.
    pub best_move: Move,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Move>,
}

pub struct Searcher {
    tt: Arc<TranspositionTable>,
    stop: Arc<AtomicBool>,
    /// Lazy SMP helpers (`Threads - 1` of them). Each searches the same root with its own
    /// state and shares only the transposition table; the main thread decides the move.
    helpers: Vec<Searcher>,
    /// Set by the main thread when it finishes, to stop the helpers.
    helper_stop: Arc<AtomicBool>,
    /// Nodes searched by the helpers in the current search (updated every 2048 nodes).
    helper_nodes: Arc<AtomicU64>,
    /// For a helper: the main thread's `helper_nodes`, where this helper adds its nodes.
    node_sink: Option<Arc<AtomicU64>>,
    // Per-search state.
    limits: SearchLimits,
    start: Instant,
    nodes: u64,
    seldepth: usize,
    stopped: bool,
    depth_done: u32,
    /// Hashes of the positions played so far: game history, the root, then the search path.
    stack: Vec<u64>,
    pv: Vec<[Move; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    /// The neural network, if one is loaded; otherwise the hand-written evaluation is used.
    net: Option<Arc<Network>>,
    /// One NNUE accumulator per ply (index = ply), updated before each move is made.
    acc: Vec<Accumulator>,
    /// Killers, history and counter-moves for ordering quiet moves.
    heur: Heuristics,
    /// The move made at each ply of the current line (`Move::NULL` for a null move).
    move_stack: [Move; MAX_PLY],
    /// Null moves tried in the last search (diagnostics and tests).
    null_moves: u64,
}

impl Searcher {
    pub fn new(tt_mb: usize) -> Searcher {
        Searcher::with_table(Arc::new(TranspositionTable::new(tt_mb)))
    }

    fn with_table(tt: Arc<TranspositionTable>) -> Searcher {
        // Build the attack tables now (about 0.3 s) rather than inside the first search.
        cb_core::attacks::init();
        Searcher {
            tt,
            stop: Arc::new(AtomicBool::new(false)),
            helpers: Vec::new(),
            helper_stop: Arc::new(AtomicBool::new(false)),
            helper_nodes: Arc::new(AtomicU64::new(0)),
            node_sink: None,
            limits: SearchLimits::default(),
            start: Instant::now(),
            nodes: 0,
            seldepth: 0,
            stopped: false,
            depth_done: 0,
            stack: Vec::new(),
            pv: vec![[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            net: None,
            acc: Vec::new(),
            heur: Heuristics::new(),
            move_stack: [Move::NULL; MAX_PLY],
            null_moves: 0,
        }
    }

    /// Switches to the neural-network evaluation (`Some`) or the hand-written one (`None`).
    pub fn set_network(&mut self, net: Option<Arc<Network>>) {
        for h in &mut self.helpers {
            h.set_network(net.clone());
        }
        self.acc = if net.is_some() {
            vec![
                Accumulator {
                    v: [[0; cb_nnue::HIDDEN]; 2]
                };
                MAX_PLY + 1
            ]
        } else {
            Vec::new()
        };
        self.net = net;
    }

    pub fn uses_network(&self) -> bool {
        self.net.is_some()
    }

    /// Number of search threads, the main thread included (UCI `Threads`, 1-64).
    pub fn set_threads(&mut self, threads: usize) {
        let helpers = threads.clamp(1, 64) - 1;
        self.helpers.truncate(helpers);
        while self.helpers.len() < helpers {
            let mut h = Searcher::with_table(Arc::clone(&self.tt));
            h.stop = Arc::clone(&self.helper_stop);
            h.node_sink = Some(Arc::clone(&self.helper_nodes));
            h.set_network(self.net.clone());
            self.helpers.push(h);
        }
    }

    pub fn threads(&self) -> usize {
        self.helpers.len() + 1
    }

    /// Replaces the transposition table with an empty one of about `mb` megabytes.
    pub fn set_hash(&mut self, mb: usize) {
        self.tt = Arc::new(TranspositionTable::new(mb));
        for h in &mut self.helpers {
            h.tt = Arc::clone(&self.tt);
        }
    }

    /// Slots in the transposition table (tests and diagnostics).
    pub fn tt_len(&self) -> usize {
        self.tt.len()
    }

    /// Static evaluation of `pos` at `ply`, from the side to move's point of view.
    fn eval(&self, pos: &Position, ply: usize) -> i32 {
        match self.net.as_deref() {
            Some(net) => net.evaluate(&self.acc[ply], pos.side_to_move),
            None => evaluate(pos),
        }
    }

    /// Prepares the accumulator of `ply + 1` for `m`; call before `pos.make_move(m)`.
    fn prepare_move(&mut self, pos: &Position, m: Move, ply: usize) {
        if let Some(net) = self.net.as_deref() {
            let next = self.acc[ply].after_move(net, pos, m);
            self.acc[ply + 1] = next;
        }
    }

    /// A handle another thread can use to stop the search: `flag.store(true, ...)`. The
    /// caller resets it to `false` before starting a search.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Forget everything learned (`ucinewgame`).
    pub fn clear(&mut self) {
        self.tt.clear();
        self.heur.clear();
        for h in &mut self.helpers {
            h.heur.clear();
        }
    }

    /// Number of null moves tried in the last search.
    pub fn null_move_count(&self) -> u64 {
        self.null_moves
    }

    /// Read access to the move-ordering heuristics (for tests and diagnostics).
    pub fn heuristics(&self) -> &Heuristics {
        &self.heur
    }

    /// Searches `pos`. `history` holds the hashes of the positions that occurred earlier in
    /// the game (not including `pos`), for repetition detection. `on_info` is called after
    /// every completed iteration. With helpers (`set_threads`), they search the same root on
    /// their own threads until this search ends; the result is still the main thread's.
    pub fn search(
        &mut self,
        pos: &Position,
        history: &[u64],
        limits: SearchLimits,
        on_info: &mut dyn FnMut(&SearchInfo),
    ) -> SearchResult {
        self.tt.new_search();
        if self.helpers.is_empty() {
            return self.iterate(pos, history, limits, 1, on_info);
        }
        self.helper_stop.store(false, Ordering::Relaxed);
        self.helper_nodes.store(0, Ordering::Relaxed);
        // Helpers ignore the clock and node limit: they run until the main thread is done.
        let helper_limits = SearchLimits {
            max_depth: limits.max_depth,
            infinite: true,
            ..SearchLimits::default()
        };
        let mut helpers = std::mem::take(&mut self.helpers);
        let result = std::thread::scope(|s| {
            for (i, h) in helpers.iter_mut().enumerate() {
                let limits = helper_limits.clone();
                // Alternate start depths so the helpers are not in lockstep with the main
                // thread or each other.
                let start_depth = 1 + (i as u32 + 1) % 2;
                s.spawn(move || h.iterate(pos, history, limits, start_depth, &mut |_| {}));
            }
            let r = self.iterate(pos, history, limits, 1, on_info);
            self.helper_stop.store(true, Ordering::Relaxed);
            r
        });
        let helper_nodes: u64 = helpers.iter().map(|h| h.nodes).sum();
        self.helpers = helpers;
        SearchResult {
            nodes: result.nodes + helper_nodes,
            ..result
        }
    }

    /// Iterative deepening from `start_depth` (the body of one thread's search).
    fn iterate(
        &mut self,
        pos: &Position,
        history: &[u64],
        limits: SearchLimits,
        start_depth: u32,
        on_info: &mut dyn FnMut(&SearchInfo),
    ) -> SearchResult {
        let mut pos = pos.clone();
        self.limits = limits;
        self.start = Instant::now();
        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.depth_done = 0;
        self.stack.clear();
        self.stack.extend_from_slice(history);
        self.stack.push(pos.hash);
        self.heur.new_search();
        self.move_stack = [Move::NULL; MAX_PLY];
        self.null_moves = 0;
        if let Some(net) = self.net.as_deref() {
            self.acc[0] = Accumulator::refresh(net, &pos);
        }

        let root_moves = pos.legal_moves();
        if root_moves.is_empty() {
            let score = if pos.in_check() { -MATE } else { 0 };
            return SearchResult {
                best_move: Move::NULL,
                score,
                depth: 0,
                nodes: 0,
                time_ms: 0,
                pv: Vec::new(),
            };
        }

        // Always have a legal answer, even if we are stopped before depth 1 finishes.
        let mut best_move = root_moves[0];
        let mut best_score = 0;
        let mut best_pv = vec![best_move];
        let mut depth_reached = 0;

        for depth in start_depth..=self.limits.max_depth {
            if depth > start_depth && !self.limits.infinite {
                if let Some(soft) = self.limits.soft_time {
                    if self.start.elapsed() >= soft {
                        break;
                    }
                }
            }
            let score = self.aspiration(&mut pos, depth as i32, best_score);
            if self.stopped {
                // A partly searched iteration still has a valid best move if the first root
                // move was fully searched (it is tried first, so it is the previous best).
                if self.pv_len[0] > 0 {
                    best_move = self.pv[0][0];
                    best_pv = self.pv[0][..self.pv_len[0]].to_vec();
                }
                break;
            }
            depth_reached = depth;
            self.depth_done = depth;
            best_score = score;
            // An iteration that set no root PV keeps the previous answer: pv[0] may hold a
            // move from an earlier search.
            if self.pv_len[0] > 0 {
                best_move = self.pv[0][0];
                best_pv = self.pv[0][..self.pv_len[0]].to_vec();
            }

            let time_ms = self.start.elapsed().as_millis() as u64;
            let nodes = self.nodes + self.helper_nodes.load(Ordering::Relaxed);
            on_info(&SearchInfo {
                depth,
                seldepth: self.seldepth as u32,
                score,
                nodes,
                time_ms,
                nps: nodes * 1000 / time_ms.max(1),
                hashfull: self.tt.hashfull(),
                pv: best_pv.clone(),
            });

            // A forced mate that is already proven by this depth cannot be improved.
            if is_mate_score(score) && (MATE - score.abs()) <= depth as i32 {
                break;
            }
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: depth_reached,
            nodes: self.nodes,
            time_ms: self.start.elapsed().as_millis() as u64,
            pv: best_pv,
        }
    }

    /// Root search with an aspiration window around the previous iteration's score: a narrow
    /// window searches faster; if the score falls outside it, widen that side and search
    /// again.
    fn aspiration(&mut self, pos: &mut Position, depth: i32, prev: i32) -> i32 {
        if depth < 5 || is_mate_score(prev) {
            return self.negamax(pos, -INFINITY, INFINITY, depth, 0);
        }
        let mut delta = 25;
        let mut alpha = (prev - delta).max(-INFINITY);
        let mut beta = (prev + delta).min(INFINITY);
        loop {
            let score = self.negamax(pos, alpha, beta, depth, 0);
            if self.stopped {
                return score;
            }
            if score <= alpha {
                alpha = (score - delta).max(-INFINITY);
            } else if score >= beta {
                beta = (score + delta).min(INFINITY);
            } else {
                return score;
            }
            delta *= 2;
            if delta > 1000 {
                alpha = -INFINITY;
                beta = INFINITY;
            }
        }
    }

    /// Checks the stop flag, the node limit and the hard time limit.
    fn check_stop(&mut self) {
        if self.stop.load(Ordering::Relaxed) || self.nodes >= self.limits.max_nodes {
            self.stopped = true;
        } else if !self.limits.infinite && self.depth_done >= 1 {
            if let Some(hard) = self.limits.hard_time {
                if self.start.elapsed() >= hard {
                    self.stopped = true;
                }
            }
        }
    }

    fn count_node(&mut self, ply: usize) {
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        if self.nodes & 2047 == 0 {
            if let Some(sink) = &self.node_sink {
                sink.fetch_add(2048, Ordering::Relaxed);
            }
            self.check_stop();
        }
    }

    /// Has the current position (the last entry of `stack`) occurred before in the line?
    fn is_repetition(&self, pos: &Position) -> bool {
        let n = self.stack.len();
        let reach = (pos.halfmove_clock as usize).min(n - 1);
        let mut back = 4;
        while back <= reach {
            if self.stack[n - 1 - back] == pos.hash {
                return true;
            }
            back += 2;
        }
        false
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        mut alpha: i32,
        beta: i32,
        depth: i32,
        ply: usize,
    ) -> i32 {
        self.pv_len[ply] = 0;
        if depth <= 0 {
            return self.quiescence(pos, alpha, beta, ply);
        }
        self.count_node(ply);
        if self.stopped {
            return 0;
        }
        if ply > 0 && (self.is_repetition(pos) || insufficient_material(pos)) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(pos, ply);
        }
        let in_check = pos.in_check();
        // Check extension: positions in check are searched one ply deeper.
        let depth = if in_check { depth + 1 } else { depth };

        let pv_node = beta - alpha > 1;
        let mut tt_move = Move::NULL;
        if let Some(e) = self.tt.probe(pos.hash) {
            tt_move = e.best_move;
            if ply > 0 && !pv_node && i32::from(e.depth) >= depth && pos.halfmove_clock < 90 {
                let score = score_from_tt(i32::from(e.score), ply);
                let cutoff = match e.bound {
                    Bound::Exact => true,
                    Bound::Lower => score >= beta,
                    Bound::Upper => score <= alpha,
                    Bound::None => false,
                };
                if cutoff {
                    return score;
                }
            }
        }

        let static_eval = if in_check {
            -INFINITY
        } else {
            self.eval(pos, ply)
        };

        // Reverse futility pruning: far above beta at low depth, assume it stays that way.
        if !pv_node
            && !in_check
            && ply > 0
            && depth <= 8
            && !is_mate_score(beta)
            && static_eval - 80 * depth >= beta
        {
            return static_eval;
        }

        // Null-move pruning: if passing the move still leaves us above beta after a reduced
        // search, the real position is almost surely above beta too.
        if !pv_node
            && !in_check
            && ply > 0
            && depth >= 3
            && static_eval >= beta
            && !self.move_stack[ply - 1].is_null()
            && has_non_pawn_material(pos, pos.side_to_move)
        {
            let r = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
            self.null_moves += 1;
            if self.net.is_some() {
                self.acc[ply + 1] = self.acc[ply];
            }
            self.move_stack[ply] = Move::NULL;
            let undo = pos.make_null_move();
            self.stack.push(pos.hash);
            let score = -self.negamax(pos, -beta, -beta + 1, depth - 1 - r, ply + 1);
            self.stack.pop();
            pos.unmake_null_move(undo);
            if self.stopped {
                return 0;
            }
            if score >= beta {
                return if is_mate_score(score) { beta } else { score };
            }
        }

        let mut moves = pos.legal_moves();
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        // At the root we still need a move, even if the game is already drawn by the 50-move
        // rule; returning here left the root PV unset and a stale move from the previous
        // search was played (seen in timed self-play at halfmove clock 100).
        if ply > 0 && pos.halfmove_clock >= 100 {
            return 0;
        }
        // The opponent's previous move (piece now on its destination), for counter-moves.
        let prev = if ply > 0 && !self.move_stack[ply - 1].is_null() {
            let to = self.move_stack[ply - 1].to();
            pos.piece_at(to).map(|p| (p, to))
        } else {
            None
        };
        let counter = self.heur.counter_move(prev);
        let killers = self.heur.killers(ply);
        let mut scores = [0i32; 256];
        score_moves(pos, &moves, tt_move, &self.heur, ply, counter, &mut scores);

        let alpha_orig = alpha;
        let mut best_score = -INFINITY;
        let mut best_move = Move::NULL;
        let mut quiets_tried = MoveList::new();
        for i in 0..moves.len() {
            let m = pick_best(&mut moves, &mut scores, i);
            self.prepare_move(pos, m, ply);
            self.move_stack[ply] = m;
            // Late move reductions: quiet moves ordered late are rarely best.
            let reducible = depth >= 3
                && i >= if pv_node { 3 } else { 2 }
                && is_quiet(m)
                && !in_check
                && m != killers[0]
                && m != killers[1]
                && m != counter;
            let history = self.heur.history(pos.side_to_move, m);
            // Futility pruning: a quiet move cannot lift a hopeless position above alpha.
            let futile = !pv_node
                && !in_check
                && depth <= 4
                && i > 0
                && is_quiet(m)
                && static_eval + 100 + 150 * depth <= alpha;
            let undo = pos.make_move(m);
            if futile && !pos.in_check() {
                pos.unmake_move(m, undo);
                continue;
            }
            self.stack.push(pos.hash);
            // Principal variation search: the first move gets the full window; later moves are
            // expected to be worse, so first prove it with a zero-width window.
            let score = if i == 0 {
                -self.negamax(pos, -beta, -alpha, depth - 1, ply + 1)
            } else {
                let mut r = 0;
                if reducible && !pos.in_check() {
                    r = lmr_reduction(depth, i + 1) - i32::from(pv_node) + i32::from(history < 0);
                    r = r.clamp(0, depth - 2);
                }
                let mut s = -self.negamax(pos, -alpha - 1, -alpha, depth - 1 - r, ply + 1);
                if r > 0 && s > alpha && !self.stopped {
                    s = -self.negamax(pos, -alpha - 1, -alpha, depth - 1, ply + 1);
                }
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(pos, -beta, -alpha, depth - 1, ply + 1);
                }
                s
            };
            self.stack.pop();
            pos.unmake_move(m, undo);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    self.update_pv(ply, m);
                    if alpha >= beta {
                        if is_quiet(m) {
                            let side = pos.side_to_move;
                            self.heur.record_cutoff(
                                side,
                                m,
                                depth,
                                ply,
                                prev,
                                quiets_tried.as_slice(),
                            );
                        }
                        break;
                    }
                }
            }
            if is_quiet(m) {
                quiets_tried.push(m);
            }
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > alpha_orig {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(
            pos.hash,
            best_move,
            score_to_tt(best_score, ply) as i16,
            depth.min(127) as i8,
            bound,
        );
        best_score
    }

    fn quiescence(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv_len[ply] = 0;
        self.count_node(ply);
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(pos, ply);
        }
        let in_check = pos.in_check();
        let mut best_score;
        let mut moves;
        if in_check {
            // No standing pat when in check: every evasion must be considered.
            moves = pos.legal_moves();
            if moves.is_empty() {
                return -MATE + ply as i32;
            }
            best_score = -INFINITY;
        } else {
            let stand_pat = self.eval(pos, ply);
            if stand_pat >= beta {
                return stand_pat;
            }
            alpha = alpha.max(stand_pat);
            best_score = stand_pat;
            moves = MoveList::new();
            generate_captures(pos, &mut moves);
        }
        let mut scores = [0i32; 256];
        score_moves(
            pos,
            &moves,
            Move::NULL,
            &self.heur,
            ply,
            Move::NULL,
            &mut scores,
        );
        for i in 0..moves.len() {
            let m = pick_best(&mut moves, &mut scores, i);
            // Captures that lose material are not worth searching here.
            if !in_check && !m.is_promotion() && !pos.see_ge(m, 0) {
                continue;
            }
            self.prepare_move(pos, m, ply);
            let undo = pos.make_move(m);
            self.stack.push(pos.hash);
            let score = -self.quiescence(pos, -beta, -alpha, ply + 1);
            self.stack.pop();
            pos.unmake_move(m, undo);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best_score
    }

    /// Records `m` as the best move at `ply`, followed by the child's principal variation.
    fn update_pv(&mut self, ply: usize, m: Move) {
        let child_len = self.pv_len[ply + 1];
        let (upper, lower) = self.pv.split_at_mut(ply + 1);
        upper[ply][0] = m;
        upper[ply][1..=child_len].copy_from_slice(&lower[0][..child_len]);
        self.pv_len[ply] = child_len + 1;
    }
}

/// Mate scores are stored relative to the node, not the root.
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

/// Late-move reduction for `depth` and move number `n` (1-based):
/// `floor(0.75 + ln(depth) * ln(n) / 2.25)`.
fn lmr_reduction(depth: i32, n: usize) -> i32 {
    static TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [[0; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (m, r) in row.iter_mut().enumerate().skip(1) {
                *r = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32;
            }
        }
        t
    });
    table[(depth.max(0) as usize).min(63)][n.min(63)]
}

/// Whether `side` has a knight, bishop, rook or queen (null-move zugzwang guard).
pub fn has_non_pawn_material(pos: &Position, side: Color) -> bool {
    [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ]
    .iter()
    .any(|&pt| pos.pieces_of(side, pt).any())
}

/// K vs K and K + one minor piece vs K are dead draws.
fn insufficient_material(pos: &Position) -> bool {
    let heavy_or_pawn = [PieceType::Pawn, PieceType::Rook, PieceType::Queen]
        .iter()
        .any(|&pt| pos.pieces_of(Color::White, pt).any() || pos.pieces_of(Color::Black, pt).any());
    if heavy_or_pawn {
        return false;
    }
    let minors: u32 = [PieceType::Knight, PieceType::Bishop]
        .iter()
        .map(|&pt| {
            pos.pieces_of(Color::White, pt).count() + pos.pieces_of(Color::Black, pt).count()
        })
        .sum();
    minors <= 1
}

/// Move ordering scores: hash move, captures that do not lose material (SEE >= 0) by
/// MVV-LVA, queen promotions, killers, counter-move, other quiets by history, then losing
/// captures.
fn score_moves(
    pos: &Position,
    moves: &MoveList,
    tt_move: Move,
    heur: &Heuristics,
    ply: usize,
    counter: Move,
    scores: &mut [i32; 256],
) {
    let side = pos.side_to_move;
    for (i, &m) in moves.iter().enumerate() {
        scores[i] = if m == tt_move && !tt_move.is_null() {
            1 << 20
        } else if m.is_capture() {
            let victim = if m.is_en_passant() {
                PieceType::Pawn.index()
            } else {
                pos.piece_at(m.to()).map_or(0, |p| p.piece_type.index())
            };
            let attacker = pos.piece_at(m.from()).map_or(0, |p| p.piece_type.index());
            let mvv_lva = 100 * (victim as i32 + 1) - attacker as i32;
            // Winning or even captures first; losing ones after the quiet moves.
            if pos.see_ge(m, 0) {
                100_000 + mvv_lva
            } else {
                -100_000 + mvv_lva
            }
        } else if m.promotion_piece() == Some(PieceType::Queen) {
            90_000
        } else if m.is_promotion() {
            -50_000 // under-promotions: rarely useful
        } else {
            heur.quiet_score(side, m, ply, counter)
        };
    }
}

fn is_quiet(m: Move) -> bool {
    !m.is_capture() && !m.is_promotion()
}

/// Swaps the best-scored remaining move into slot `start` and returns it.
fn pick_best(moves: &mut MoveList, scores: &mut [i32; 256], start: usize) -> Move {
    let slice = moves.as_mut_slice();
    let mut best = start;
    for j in start + 1..slice.len() {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    slice.swap(start, best);
    scores.swap(start, best);
    slice[start]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cb_core::notation::{move_to_uci, parse_uci};

    fn run(fen: &str, depth: u32) -> SearchResult {
        let pos = Position::from_fen(fen).unwrap();
        Searcher::new(16).search(&pos, &[], SearchLimits::depth(depth), &mut |_| {})
    }

    #[test]
    fn finds_mate_in_one() {
        let r = run("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 4);
        assert_eq!(move_to_uci(r.best_move), "d1d8");
        assert_eq!(r.score, MATE - 1);
        assert_eq!(mate_in_moves(r.score), Some(1));
    }

    #[test]
    fn finds_scholars_mate() {
        let r = run(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            4,
        );
        assert_eq!(move_to_uci(r.best_move), "h5f7");
        assert!(is_mate_score(r.score) && r.score > 0);
    }

    #[test]
    fn finds_rook_ladder_mate_in_two() {
        let r = run("6k1/8/8/8/8/8/1R6/R5K1 w - - 0 1", 6);
        assert_eq!(r.score, MATE - 3, "{r:?}");
        let first = move_to_uci(r.best_move);
        assert!(first == "a1a7" || first == "b2b7", "{first}");
        assert_eq!(mate_in_moves(r.score), Some(2));
    }

    #[test]
    fn takes_a_hanging_queen() {
        let r = run("4k3/8/8/3q4/8/8/3R4/3K4 w - - 0 1", 4);
        assert_eq!(move_to_uci(r.best_move), "d2d5");
        assert!(r.score > 500);
    }

    #[test]
    fn checkmated_and_stalemated_roots_have_no_move() {
        let mate =
            Position::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
                .unwrap();
        let r = Searcher::new(1).search(&mate, &[], SearchLimits::depth(3), &mut |_| {});
        assert!(r.best_move.is_null());
        assert_eq!(r.score, -MATE);
        let stale = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let r = Searcher::new(1).search(&stale, &[], SearchLimits::depth(3), &mut |_| {});
        assert!(r.best_move.is_null());
        assert_eq!(r.score, 0);
    }

    #[test]
    fn repetition_in_the_game_history_is_a_draw() {
        // White has only a king against a queen. Shuffling Kg1-h1-g1 with Black's king
        // repeats the position, and a draw beats every other move.
        let start = Position::from_fen("6k1/8/8/8/8/8/q7/6K1 w - - 0 1").unwrap();
        let mut pos = start.clone();
        let mut history = Vec::new();
        for uci in ["g1h1", "g8h8", "h1g1", "h8g8"] {
            history.push(pos.hash);
            let m = parse_uci(&pos, uci).unwrap();
            pos.make_move(m);
        }
        assert_eq!(pos.hash, start.hash, "the shuffle must return to the start");
        // `history` now holds the four earlier positions; the root equals the first of them.
        let r = Searcher::new(4).search(&pos, &history, SearchLimits::depth(5), &mut |_| {});
        assert_eq!(move_to_uci(r.best_move), "g1h1", "{r:?}");
        assert_eq!(r.score, 0);
    }

    #[test]
    fn insufficient_material_detection() {
        let draw = |fen: &str| insufficient_material(&Position::from_fen(fen).unwrap());
        assert!(draw("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
        assert!(draw("4k3/8/8/8/8/8/8/3NK3 w - - 0 1"));
        assert!(draw("4kb2/8/8/8/8/8/8/4K3 w - - 0 1"));
        assert!(!draw("4k3/8/8/8/8/8/8/3RK3 w - - 0 1"));
        assert!(!draw("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"));
        assert!(!draw("4k3/8/8/8/8/8/8/2NNK3 w - - 0 1"));
    }

    #[test]
    fn fifty_move_rule_scores_zero() {
        let r = run("4k3/8/8/8/8/8/8/3QK3 w - - 100 80", 3);
        assert_eq!(r.score, 0);
    }

    #[test]
    fn stop_flag_ends_the_search_quickly() {
        let pos = Position::startpos();
        let mut searcher = Searcher::new(16);
        let flag = searcher.stop_flag();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            flag.store(true, Ordering::Relaxed);
        });
        let start = Instant::now();
        let limits = SearchLimits {
            infinite: true,
            ..SearchLimits::default()
        };
        let r = searcher.search(&pos, &[], limits, &mut |_| {});
        let elapsed = start.elapsed();
        stopper.join().unwrap();
        eprintln!(
            "stop test: {elapsed:?}, depth {}, nodes {}",
            r.depth, r.nodes
        );
        assert!(elapsed < Duration::from_millis(150), "took {elapsed:?}");
        assert!(pos.legal_moves().contains(r.best_move));
    }

    #[test]
    fn hard_time_limit_is_respected() {
        let pos = Position::startpos();
        let mut searcher = Searcher::new(16);
        let start = Instant::now();
        let r = searcher.search(&pos, &[], SearchLimits::movetime(200), &mut |_| {});
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(300), "took {elapsed:?}");
        assert!(pos.legal_moves().contains(r.best_move));
    }

    #[test]
    fn fifty_move_draw_at_the_root_still_returns_a_legal_move() {
        // From timed self-play: the searcher first searched another position, then got this
        // one with the halfmove clock at 100 and answered with the earlier search's move. The
        // earlier position here is the start position, so its move cannot be legal below.
        let mut searcher = Searcher::new(16);
        let depth = |d| SearchLimits {
            max_depth: d,
            ..SearchLimits::default()
        };
        searcher.search(&Position::startpos(), &[], depth(6), &mut |_| {});
        let pos = Position::from_fen("8/2B5/p7/2p2k1p/2Pbp3/6PP/P7/3K4 b - - 100 83").unwrap();
        let r = searcher.search(&pos, &[], depth(6), &mut |_| {});
        assert!(pos.legal_moves().contains(r.best_move), "{r:?}");
    }

    #[test]
    fn node_limit_returns_a_legal_move() {
        let pos = Position::startpos();
        let limits = SearchLimits {
            max_nodes: 5_000,
            ..SearchLimits::default()
        };
        let r = Searcher::new(16).search(&pos, &[], limits, &mut |_| {});
        assert!(pos.legal_moves().contains(r.best_move));
        assert!(r.nodes < 20_000);
    }

    #[test]
    fn lmr_table_values() {
        assert_eq!(lmr_reduction(1, 1), 0);
        assert_eq!(lmr_reduction(3, 4), 1); // 0.75 + 1.099 * 1.386 / 2.25 = 1.43
        assert_eq!(lmr_reduction(10, 20), 3); // 0.75 + 2.303 * 2.996 / 2.25 = 3.82
        assert!(lmr_reduction(63, 63) >= lmr_reduction(20, 20));
    }

    #[test]
    fn null_move_guard_in_pawn_endings() {
        let start = Position::startpos();
        assert!(has_non_pawn_material(&start, Color::White));
        assert!(has_non_pawn_material(&start, Color::Black));
        let kp = Position::from_fen("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1").unwrap();
        assert!(!has_non_pawn_material(&kp, Color::White));
        assert!(!has_non_pawn_material(&kp, Color::Black));
        let mut s = Searcher::new(16);
        s.search(&kp, &[], SearchLimits::depth(10), &mut |_| {});
        assert_eq!(s.null_move_count(), 0);
        // In a middlegame the search does use null moves.
        s.search(&start, &[], SearchLimits::depth(7), &mut |_| {});
        assert!(s.null_move_count() > 0);
    }

    #[test]
    fn history_fills_and_stays_bounded() {
        let pos = Position::startpos();
        let mut s = Searcher::new(16);
        s.search(&pos, &[], SearchLimits::depth(6), &mut |_| {});
        let side = Color::White;
        let values: Vec<i32> = pos
            .legal_moves()
            .iter()
            .map(|&m| s.heuristics().history(side, m))
            .collect();
        assert!(values.iter().any(|&h| h != 0), "history stayed empty");
        assert!(values
            .iter()
            .all(|&h| h.abs() <= crate::ordering::HISTORY_MAX));
    }

    #[test]
    fn mate_scores_survive_the_transposition_table() {
        // Searching the same mate twice with a warm table gives the same score.
        let pos = Position::from_fen("6k1/8/8/8/8/8/1R6/R5K1 w - - 0 1").unwrap();
        let mut s = Searcher::new(16);
        let a = s.search(&pos, &[], SearchLimits::depth(6), &mut |_| {});
        let b = s.search(&pos, &[], SearchLimits::depth(6), &mut |_| {});
        assert_eq!(a.score, MATE - 3);
        assert_eq!(b.score, MATE - 3);
    }

    #[test]
    #[ignore = "prints the depth reached in one second; run with --release --nocapture"]
    fn depth_in_one_second() {
        let pos = Position::startpos();
        let mut last = None;
        let r = Searcher::new(64).search(&pos, &[], SearchLimits::movetime(1000), &mut |i| {
            last = Some(i.clone());
        });
        let i = last.unwrap();
        eprintln!(
            "depth in 1 s from the start position: {} (seldepth {}), {} nodes, {} knps, best {}",
            r.depth,
            i.seldepth,
            r.nodes,
            r.nodes / r.time_ms.max(1),
            move_to_uci(r.best_move)
        );
    }
}
