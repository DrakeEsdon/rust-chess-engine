//! Search and evaluation.

pub mod eval;
pub mod ordering;
pub mod search;
pub mod time;
pub mod tt;

pub use search::{
    is_mate_score, mate_in_moves, SearchInfo, SearchLimits, SearchResult, Searcher, INFINITY, MATE,
};
