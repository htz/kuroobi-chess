// Converts a database of evaluated positions (JSON lines on stdin) into training records.
// Usage: evalconv <out.rec> [max records] < positions.jsonl
// Input line: {"fen":"<board> <side> <castling> <en passant>","evals":[{"pvs":[{"cp":N,"line":"<moves>"},...],"knodes":N,"depth":N},...]}
//   The score is in centipawns from white's side. Of several evaluations the deepest is used, and its first line.
// Output record (68 bytes): board 64 (engine piece codes, a1 first), side to move 1, score i16 (from the side to move), 1 unused.
// Skipped: mate scores, positions in check, and positions whose best move is a capture or a promotion (their static
// value is not settled, so they teach the evaluation little).
use kuroobi::pos::Pos;
use kuroobi::types::*;
use std::io::{BufRead, BufWriter, Write};

/// The text after `key` up to the closing quote
fn string_after<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let rest = &s[s.find(key)? + key.len()..];
    Some(&rest[..rest.find('"')?])
}

/// The integer after `key`
fn int_after(s: &str, key: &str) -> Option<i32> {
    let rest = &s[s.find(key)? + key.len()..];
    let end = rest.find(|c: char| c != '-' && !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out = BufWriter::new(std::fs::File::create(&args[1]).expect("cannot create the output"));
    let max: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(u64::MAX);
    let (mut read, mut written) = (0u64, 0u64);
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        read += 1;
        let Some(fen) = string_after(&line, "\"fen\":\"") else { continue };
        // Each evaluation starts with its lines and ends with its depth
        let mut best: Option<(i32, &str)> = None;
        for eval in line.split("\"pvs\":[").skip(1) {
            let depth = int_after(eval, "\"depth\":").unwrap_or(0);
            if best.map_or(true, |(d, _)| depth > d) {
                best = Some((depth, eval));
            }
        }
        let Some((_, eval)) = best else { continue };
        let first = &eval[..eval.find('}').unwrap_or(eval.len())];
        let (Some(cp), Some(pv)) = (int_after(first, "\"cp\":"), string_after(first, "\"line\":\"")) else { continue };
        let Some(pos) = Pos::from_fen(fen) else { continue };
        if pos.in_check() {
            continue;
        }
        let Some(m) = pv.split(' ').next().and_then(|s| pos.parse_uci(s)) else { continue };
        if pos.is_capture(m) || m.kind() == PROMOTION {
            continue;
        }
        let score = if pos.side == WHITE { cp } else { -cp }.clamp(-32000, 32000) as i16;
        let mut rec = [0u8; 68];
        rec[..64].copy_from_slice(&pos.board.0);
        rec[64] = pos.side as u8;
        rec[65..67].copy_from_slice(&score.to_le_bytes());
        out.write_all(&rec).unwrap();
        written += 1;
        if written >= max {
            break;
        }
    }
    out.flush().unwrap();
    eprintln!("read {read} lines, wrote {written} records");
}
