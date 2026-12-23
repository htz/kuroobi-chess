// Checks the board, move generation, make/unmake, keys and check detection against an independent rules implementation
// (the referee's), and move generation against known perft values.
// Usage: verify [games] [perft depth]
#[path = "../../../referee/src/rules.rs"]
mod rules;

use kuroobi::movegen::{generate, Gen, MoveList, MAX_MOVES};
use kuroobi::pos::Pos;
use kuroobi::types::*;
use std::collections::BTreeSet;
use std::time::Instant;

/// Known perft values: (FEN, values for depth 1, 2, ...)
const PERFT: &[(&str, &[u64])] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2_039, 97_862, 4_085_603, 193_690_690]),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2_812, 43_238, 674_624, 11_030_083]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9_467, 422_333, 15_833_292]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1_486, 62_379, 2_103_487, 89_941_194]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2_079, 89_890, 3_894_594, 164_075_551]),
];

fn fen_of(r: &rules::Pos) -> String {
    let mut s = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let v = r.b[rank * 8 + file];
            if v == 0 {
                empty += 1;
                continue;
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
                empty = 0;
            }
            let c = b"?pnbrqk"[v.unsigned_abs() as usize] as char;
            s.push(if v > 0 { c.to_ascii_uppercase() } else { c });
        }
        if empty > 0 {
            s.push_str(&empty.to_string());
        }
        if rank > 0 {
            s.push('/');
        }
    }
    let castle: String = [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')].iter().filter(|(b, _)| r.castle & b != 0).map(|x| x.1).collect();
    let ep = r.ep.map_or("-".to_string(), |sq| square_name(sq as usize));
    format!("{s} {} {} {ep} 0 1", if r.white { 'w' } else { 'b' }, if castle.is_empty() { "-" } else { &castle })
}

fn ucis(v: &MoveList) -> BTreeSet<String> {
    v.iter().map(|s| s.mv.uci()).collect()
}

fn gen(p: &Pos, kind: Gen) -> MoveList {
    let mut v = MoveList::new(MAX_MOVES);
    generate(p, kind, &mut v);
    v
}

/// Value of the exchange started by `m`, by playing it out: each side recaptures with its least valuable piece, or stops.
/// The king may capture only when the square is no longer defended. Pins are ignored, as in see_ge
fn see(p: &Pos, m: Move) -> i32 {
    use kuroobi::bb::*;
    use kuroobi::pos::VALUE;
    fn rest(p: &Pos, to: usize, occ: u64, stm: usize, on_square: usize) -> i32 {
        let attackers = p.attackers_to(to, occ) & occ;
        let mine = attackers & p.by_color[stm];
        let Some(pt) = (PAWN..=KING).find(|&pt| mine & p.by_type[pt] != 0) else { return 0 };
        if pt == KING && attackers & p.by_color[stm ^ 1] != 0 {
            return 0;
        }
        let b = mine & p.by_type[pt];
        (VALUE[on_square] - rest(p, to, occ ^ (b & b.wrapping_neg()), stm ^ 1, pt)).max(0)
    }
    let (from, to) = (m.from(), m.to());
    VALUE[type_of(p.board[to])] - rest(p, to, p.occupied() ^ bit(from) ^ bit(to), p.side ^ 1, type_of(p.board[from]))
}

fn check_position(p: &mut Pos, r: &rules::Pos, rng: &mut impl FnMut() -> u64) {
    let fresh = Pos::from_fen(&fen_of(r)).expect("the engine rejected a position of the rules implementation");
    assert_eq!(p.board, fresh.board, "board mismatch");
    assert_eq!(p.by_type, fresh.by_type, "piece bitboards mismatch");
    assert_eq!(p.by_color, fresh.by_color, "color bitboards mismatch");
    assert_eq!(p.side, fresh.side);
    assert_eq!(p.key(), p.compute_key(), "incremental key update mismatch");
    assert_eq!(p.key(), fresh.key(), "key differs from a fresh position (castling rights or en passant)");
    assert_eq!(p.state().castle, r.castle, "castling rights mismatch");
    assert_eq!(p.in_check(), r.in_check(), "check detection mismatch");
    assert_eq!(p.checkers(), p.attackers_to(p.king_sq(p.side), p.occupied()) & p.by_color[p.side ^ 1], "checkers mismatch");
    assert_eq!(p.state().pinned, fresh.state().pinned, "pinned pieces mismatch");
    assert_eq!(p.state().pawn_key, fresh.state().pawn_key, "pawn key mismatch");
    assert_eq!(p.insufficient_material(), r.insufficient_material(), "insufficient material mismatch in {}", fen_of(r));
    // Any 16 bits must be accepted as a move exactly when they are a legal move
    let legal_set: BTreeSet<u16> = p.legal_moves().iter().map(|s| s.mv.0).collect();
    for _ in 0..256 {
        let m = Move(rng() as u16);
        assert_eq!(p.is_legal(m), legal_set.contains(&m.0), "is_legal({}) (bits {:#x}) in {}", m.uci(), m.0, fen_of(r));
    }

    let legal = p.legal_moves();
    let expect: BTreeSet<String> = r.legal().iter().map(|(m, _)| m.uci()).collect();
    assert_eq!(ucis(&legal), expect, "legal moves mismatch in {}", fen_of(r));
    assert_eq!(legal.len(), expect.len(), "generated the same move twice");

    let (caps, quiets) = (gen(p, Gen::Captures), gen(p, Gen::Quiets));
    assert_eq!(caps.len() + quiets.len(), legal.len(), "captures + quiets differ from all moves");
    let mut both = ucis(&caps);
    both.extend(ucis(&quiets));
    assert_eq!(both, expect, "captures + quiets differ from legal moves");
    for m in caps.iter().map(|s| s.mv) {
        assert!(p.is_noisy(m));
        let queen = m.kind() == PROMOTION && m.promoted() == QUEEN;
        assert!(p.board[m.to()] != 0 || m.kind() == EN_PASSANT || queen, "{} is not a capture", m.uci());
    }
    for m in quiets.iter().map(|s| s.mv) {
        assert!(!p.is_noisy(m));
        assert!(p.board[m.to()] == 0 && m.kind() != EN_PASSANT, "{} is not quiet", m.uci());
    }

    // In a debug build this also compares the incrementally updated hidden layer with a fresh one
    let _ = kuroobi::nnue::evaluate(p);
    for m in legal.iter().map(|s| s.mv) {
        assert_eq!(p.parse_uci(&m.uci()), Some(m));
        assert!(p.is_legal(m), "is_legal rejected {}", m.uci());
        let (key, board) = (p.key(), p.board);
        let (types, colors) = (p.by_type, p.by_color);
        let check = p.gives_check(m);
        // The exchange value must agree with playing the exchange out
        if m.kind() == NORMAL {
            let exact = see(p, m);
            for t in [exact - 1, exact, exact + 1] {
                assert_eq!(p.see_ge(m, t), exact >= t, "see_ge({}, {t}) with exchange value {exact} in {}", m.uci(), fen_of(r));
            }
        }
        p.do_move(m);
        assert_eq!(p.key(), p.compute_key(), "key after {}", m.uci());
        if rng() % 4 == 0 {
            let _ = kuroobi::nnue::evaluate(p);
        }
        assert_eq!(p.state().pawn_key, p.compute_pawn_key(), "pawn key after {}", m.uci());
        assert_eq!(p.in_check(), check, "gives_check mismatch: {} in {}", m.uci(), fen_of(r));
        p.undo_move(m);
        assert!(p.key() == key && p.board == board && p.by_type == types && p.by_color == colors, "undo of {} did not restore the position", m.uci());
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let games: u64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let pdepth: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rng = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let t = Instant::now();
    let mut positions = 0u64;
    let mut upcoming = 0u64;
    for _ in 0..games {
        let mut r = rules::Pos::start();
        let mut p = Pos::start();
        let mut keys: Vec<u64> = Vec::new();
        for _ in 0..300 {
            check_position(&mut p, &r, &mut rng);
            positions += 1;
            let legal = p.legal_moves();
            // A move that repeats an earlier position must be announced exactly when one exists
            keys.push(p.key());
            let n = keys.len() - 1;
            let window = (p.state().rule50 as usize).min(n);
            let mut expect = false;
            for m in legal.iter().map(|s| s.mv) {
                p.do_move(m);
                expect |= (3..=window).step_by(2).any(|i| keys[n - i] == p.key());
                p.undo_move(m);
            }
            assert_eq!(p.upcoming_repetition(1000), expect, "upcoming repetition mismatch in {}", fen_of(&r));
            assert!(!p.upcoming_repetition(0) || expect);
            upcoming += expect as u64;
            if legal.is_empty() {
                break;
            }
            // Favor captures and special moves so that open positions, promotions and castling also occur
            let special: Vec<Move> = legal.iter().map(|s| s.mv).filter(|m| p.board[m.to()] != 0 || m.kind() != NORMAL).collect();
            let m = if !special.is_empty() && rng() % 4 == 0 { special[rng() as usize % special.len()] } else { legal[rng() as usize % legal.len()].mv };
            r = r.parse_uci(&m.uci()).unwrap().1;
            p.do_move(m);
            if rng() % 8 == 0 {
                p.keep_last();
            }
        }
    }
    println!("{games} games {positions} positions match, {upcoming} with a repeating move ({:.1}s)", t.elapsed().as_secs_f64());
    for (fen, values) in PERFT {
        let mut p = Pos::from_fen(fen).unwrap();
        let t = Instant::now();
        for (d, &want) in values.iter().enumerate().take(pdepth) {
            let got = p.perft(d as u32 + 1);
            assert_eq!(got, want, "perft {} of {fen}", d + 1);
        }
        println!("perft 1..{} ok ({:.1}s) {fen}", pdepth.min(values.len()), t.elapsed().as_secs_f64());
    }
}
