// Generates training records from games the engine plays against itself.
// Usage: datagen <out prefix> <threads> <nodes per move> <records per thread>
// Each game starts with 8 or 9 random moves; then both sides search with a node limit. The record of a position holds
// the search score and the result of its game, so the network also learns which evaluations turned out wrong.
// Output record (68 bytes): board 64 (engine piece codes, a1 first), side to move 1, score i16 (from the side to move),
// result 1 (1 loss, 2 draw, 3 win for the side to move; 0 in records without a result).
// Skipped: positions in check, positions whose best move is a capture or a promotion, and mate scores.
// A game is ended early when the score stays beyond +-2500 for four plies.
use kuroobi::pos::Pos;
use kuroobi::search::{MATE_BOUND, Search};
use kuroobi::types::*;
use std::io::{BufWriter, Write};
use std::time::Duration;

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn run(path: String, mut seed: u64, nodes: u64, want: u64) {
    let mut out = BufWriter::new(std::fs::File::create(&path).expect("cannot create the output"));
    let mut search = Box::new(Search::new(Pos::start()));
    search.silent = true;
    search.max_nodes = nodes;
    let mut written = 0u64;
    let mut recs: Vec<([u8; 68], usize)> = Vec::new();
    'game: while written < want {
        search.pos.release();
        search.pos = Pos::start();
        search.seed = rng(&mut seed);
        for _ in 0..8 + (rng(&mut seed) & 1) {
            let list = search.pos.legal_moves();
            if list.is_empty() {
                continue 'game;
            }
            let m = list.as_slice()[(rng(&mut seed) % list.len() as u64) as usize].mv;
            search.pos.do_move(m);
            search.pos.keep_last();
        }
        recs.clear();
        let mut decided = 0;
        // Result from white's side: 1 loss, 2 draw, 3 win
        let result = loop {
            let side = search.pos.side;
            if search.pos.legal_moves().is_empty() {
                break if !search.pos.in_check() { 2 } else if side == WHITE { 1 } else { 3 };
            }
            if search.pos.is_draw(0) {
                break 2;
            }
            let Some(m) = search.best_move(Duration::from_secs(3600)) else { break 2 };
            let score = search.root_score;
            if !search.pos.in_check() && !search.pos.is_capture(m) && m.kind() != PROMOTION && score.abs() < MATE_BOUND {
                let mut rec = [0u8; 68];
                rec[..64].copy_from_slice(&search.pos.board.0);
                rec[64] = side as u8;
                rec[65..67].copy_from_slice(&(score as i16).to_le_bytes());
                recs.push((rec, side));
            }
            decided = if score.abs() >= 2500 { decided + 1 } else { 0 };
            if decided >= 4 {
                break if (score > 0) == (side == WHITE) { 3 } else { 1 };
            }
            search.pos.do_move(m);
            search.pos.keep_last();
        };
        for (rec, side) in recs.iter_mut() {
            rec[67] = if *side == WHITE { result } else { 4 - result };
            out.write_all(rec).unwrap();
        }
        written += recs.len() as u64;
    }
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: u64 = args[2].parse().unwrap();
    let nodes: u64 = args[3].parse().unwrap();
    let want: u64 = args[4].parse().unwrap();
    let seed = std::collections::hash_map::RandomState::new();
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let path = format!("{}_{t}.rec", args[1]);
            let s = std::hash::BuildHasher::hash_one(&seed, t) | 1;
            std::thread::spawn(move || run(path, s, nodes, want))
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
