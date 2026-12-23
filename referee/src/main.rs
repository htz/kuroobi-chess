// Referee that plays two UCI engines against each other, judging the game as the tinyai.run arena does
// Usage: referee <engineA> <engineB> <games> <movetime_ms> [jobs]
//   An engine is a command line (split at spaces), so it can be "wasihost engine.wasm --enforce".
//   Engines are restarted for every game (as in the arena), and colors alternate.
//   jobs: number of games played at the same time (default 1). With an instruction clock the results do not depend on it.
// Env REFEREE_OPENINGS: file with one opening per line (moves in UCI notation). Game pairs (one game per color) take the
//   lines in turn. Without it every game starts from the initial position, as in the arena.
// Env REFEREE_PGN: also print the moves of every game.
#[path = "rules.rs"]
mod rules;

use rules::*;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The game is drawn at this many plies
const MAX_PLIES: usize = 256;

struct Eng {
    child: Child,
    inp: ChildStdin,
    out: BufReader<ChildStdout>,
}

impl Eng {
    /// None if the engine does not answer `uci` and `isready`
    fn start(cmd: &str) -> Option<Eng> {
        let mut words = cmd.split_whitespace();
        let mut child = Command::new(words.next()?).args(words).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("failed to start engine");
        let inp = child.stdin.take().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let mut e = Eng { child, inp, out };
        e.send("uci");
        e.wait_for("uciok")?;
        e.send("isready");
        e.wait_for("readyok")?;
        Some(e)
    }
    fn send(&mut self, s: &str) {
        let _ = writeln!(self.inp, "{s}");
        let _ = self.inp.flush();
    }
    /// The first line that starts with `prefix`. None if the engine has ended (crash, or stopped at the time limit)
    fn wait_for(&mut self, prefix: &str) -> Option<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.out.read_line(&mut line).unwrap_or(0) == 0 {
                return None;
            }
            if line.starts_with(prefix) {
                return Some(line.trim().to_string());
            }
        }
    }
}

impl Drop for Eng {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Plays one game. Returns 1 = white wins, -1 = black wins, 0 = draw, and the reason. `moves` starts with the opening
fn play_game(white: &str, black: &str, movetime: u64, moves: &mut Vec<String>) -> (i32, String) {
    let mut p = Pos::start();
    let mut seen = vec![p.rep_key()];
    // Plies since the last pawn move or capture
    let mut quiet = 0;
    for mv in moves.iter() {
        let (m, next) = p.parse_uci(mv).unwrap_or_else(|| panic!("illegal move {mv} in the opening"));
        quiet = if p.is_irreversible(m) { 0 } else { quiet + 1 };
        p = next;
        seen.push(p.rep_key());
    }
    let mut engines = [Eng::start(white), Eng::start(black)];
    for (i, e) in engines.iter().enumerate() {
        if e.is_none() {
            return (if i == 0 { -1 } else { 1 }, "no answer to uci or isready".into());
        }
    }
    loop {
        let side = if p.white { 0 } else { 1 };
        let sign = if p.white { 1 } else { -1 };
        let e = engines[side].as_mut().unwrap();
        let pos_cmd = if moves.is_empty() { "position startpos".to_string() } else { format!("position startpos moves {}", moves.join(" ")) };
        e.send(&format!("{pos_cmd}\ngo movetime {movetime}"));
        let Some(line) = e.wait_for("bestmove") else { return (-sign, "no bestmove (crash or time limit)".into()) };
        let mv = line.split_whitespace().nth(1).unwrap_or("").to_string();
        if mv == "0000" || mv == "(none)" {
            return (-sign, "resign".into());
        }
        let Some((m, next)) = p.parse_uci(&mv) else { return (-sign, format!("illegal move {mv}")) };
        quiet = if p.is_irreversible(m) { 0 } else { quiet + 1 };
        p = next;
        moves.push(mv);
        seen.push(p.rep_key());
        if p.legal().is_empty() {
            return if p.in_check() { (sign, "checkmate".into()) } else { (0, "stalemate".into()) };
        }
        if p.insufficient_material() {
            return (0, "insufficient material".into());
        }
        let key = p.rep_key();
        if seen.iter().filter(|&k| *k == key).count() >= 3 {
            return (0, "threefold repetition".into());
        }
        if quiet >= 100 {
            return (0, "50-move rule".into());
        }
        if moves.len() >= MAX_PLIES {
            return (0, format!("{MAX_PLIES} plies"));
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("Usage: referee <engineA> <engineB> <games> <movetime_ms> [jobs]");
        std::process::exit(2);
    }
    let (ea, eb) = (&a[1], &a[2]);
    let games: usize = a[3].parse().unwrap();
    let movetime: u64 = a[4].parse().unwrap();
    let jobs: usize = a.get(5).map_or(1, |s| s.parse().unwrap());
    let openings: Vec<Vec<String>> = match std::env::var("REFEREE_OPENINGS") {
        Ok(f) => std::fs::read_to_string(f).expect("cannot read the openings").lines().filter(|l| !l.trim().is_empty()).map(|l| l.split_whitespace().map(String::from).collect()).collect(),
        Err(_) => Vec::new(),
    };
    let pgn = std::env::var_os("REFEREE_PGN").is_some();
    let next = AtomicUsize::new(0);
    // wins of A, wins of B, draws
    let total = Mutex::new((0, 0, 0));
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= games {
                    break;
                }
                let a_white = g % 2 == 0;
                let (wh, bl) = if a_white { (ea, eb) } else { (eb, ea) };
                let mut moves = if openings.is_empty() { Vec::new() } else { openings[g / 2 % openings.len()].clone() };
                let (r, why) = play_game(wh, bl, movetime, &mut moves);
                let a_res = if a_white { r } else { -r };
                let mut t = total.lock().unwrap();
                match a_res {
                    1 => t.0 += 1,
                    -1 => t.1 += 1,
                    _ => t.2 += 1,
                }
                if pgn {
                    println!("moves {}", moves.join(" "));
                }
                println!("Game {} A={} result={} ({}, {} plies)  [A {} / B {} / draws {}]", g + 1, if a_white { "white" } else { "black" },
                    match a_res { 1 => "A wins", -1 => "B wins", _ => "draw" }, why, moves.len(), t.0, t.1, t.2);
            });
        }
    });
    let t = total.lock().unwrap();
    println!("Total: A {} wins / B {} wins / draws {}", t.0, t.1, t.2);
}
