//! UCI entry point
use kuroobi::pos::Pos;
use kuroobi::search::Search;
use std::hash::BuildHasher;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

/// Fraction of the per-move time to use (the rest is margin for the work after the last look at the clock)
const MOVE_TIME_SHARE: f64 = 0.95;
/// Random seed for fixed-depth commands (identical behavior gives identical node counts)
const FIXED_SEED: u64 = 12345;
/// Positions searched by `bench`
const BENCH: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 0 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4r1k1/5ppp/2p5/1p1n4/3P4/1P3P2/3B2PP/2R3K1 w - - 0 30",
];

// The command handlers are separate functions that are not inlined: what they put on the stack (whole positions)
// must be gone again before the search starts, so that a small stack is enough

/// "startpos [moves ...]" or "fen <fen> [moves ...]"
#[inline(never)]
fn parse_position(words: &[&str]) -> Option<Pos> {
    let moves_at = words.iter().position(|&w| w == "moves").unwrap_or(words.len());
    let mut p = match words.first()? {
        &"startpos" => Pos::start(),
        &"fen" => Pos::from_fen(&words[1..moves_at].join(" "))?,
        _ => return None,
    };
    for uci in words.iter().skip(moves_at + 1) {
        let m = p.parse_uci(uci)?;
        p.do_move(m);
        // Game moves are never unmade
        p.keep_last();
    }
    Some(p)
}

#[inline(never)]
fn set_position(search: &mut Search, words: &[&str]) {
    // Free the old position first, so that the new one is built in the same memory instead of next to it
    search.pos.release();
    search.pos = parse_position(words).unwrap_or_else(Pos::start);
}

/// Searches fixed positions to a fixed depth and prints the node count (for measuring)
#[inline(never)]
fn bench(depth: i32) {
    let t0 = Instant::now();
    let mut total = 0;
    for fen in BENCH {
        let mut s = Search::new(Pos::from_fen(fen).unwrap());
        s.seed = FIXED_SEED;
        s.max_depth = depth;
        s.silent = true;
        s.best_move(Duration::from_secs(3600));
        total += s.nodes;
    }
    let ms = t0.elapsed().as_millis().max(1);
    println!("bench nodes {total} ms {ms} nps {}", total as u128 * 1000 / ms);
}

#[inline(never)]
fn go(search: &mut Search, words: &[&str], turn_start: Instant) {
    let value = |name: &str| words.iter().position(|&w| w == name).and_then(|i| words.get(i + 1)).and_then(|w| w.parse::<u64>().ok());
    let movetime = value("movetime").unwrap_or(100);
    let budget = Duration::from_secs_f64(movetime as f64 / 1000.0 * MOVE_TIME_SHARE).saturating_sub(turn_start.elapsed());
    search.max_depth = value("depth").map_or(kuroobi::pos::MAX_PLY as i32, |d| d as i32);
    match search.best_move(budget) {
        Some(m) => println!("bestmove {}", m.uci()),
        None => println!("bestmove 0000"),
    }
}

#[inline(never)]
fn new_search() -> Box<Search> {
    let mut search = Box::new(Search::new(Pos::start()));
    search.seed = std::collections::hash_map::RandomState::new().hash_one(0x5EED_u64);
    search
}

fn main() {
    let mut search = new_search();
    // Time the position command arrived. The move's clock starts here
    let mut turn_start = Instant::now();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied() {
            Some("uci") => println!("id name kuroobi-chess\nid author claude\nuciok"),
            Some("isready") => println!("readyok"),
            Some("position") => {
                turn_start = Instant::now();
                set_position(&mut search, &words[1..]);
            }
            Some("go") => go(&mut search, &words, turn_start),
            Some("bench") => bench(words.get(1).and_then(|w| w.parse().ok()).unwrap_or(8)),
            // Counts the leaf positions `depth` plies ahead (for checking and timing move generation)
            Some("perft") => {
                let depth = words.get(1).and_then(|w| w.parse().ok()).unwrap_or(1);
                println!("perft {depth} nodes {}", search.pos.perft(depth));
            }
            Some("quit") => break,
            _ => {}
        }
        let _ = io::stdout().flush();
    }
}
