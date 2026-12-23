//! Yields moves one at a time, most promising first.
//! Not in check: TT move -> good captures -> quiets (best first) -> bad captures -> quiets with poor statistics.
//! In check: TT move -> evasions
use crate::bb::*;
use crate::history::{ContRows, History, LOW_PLY};
use crate::movegen::*;
use crate::pos::{Pos, VALUE};
use crate::search::Search;
use crate::types::*;
use crate::util::Tbl;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    TtMove,
    MakeCaptures,
    GoodCaptures,
    MakeQuiets,
    Quiets,
    /// Bad captures, then the remaining quiets
    BadMoves,
    EvasionTtMove,
    MakeEvasions,
    Evasions,
    Done,
}

pub struct Picker {
    stage: Stage,
    tt_move: Move,
    ply: usize,
    depth: i32,
    /// Start of the range of moves used by this node
    pub start: usize,
    cur: usize,
    end: usize,
    bad_cur: usize,
    bad_end: usize,
    /// End of the bad captures within the bad moves (quiets with poor statistics follow)
    bad_captures: usize,
    quiets: usize,
    /// No more quiets after this
    pub skip_quiets: bool,
}

/// Quiets scoring below this are deferred until after bad captures
const BAD_QUIET: i32 = -14000;

impl Search {
    pub(crate) fn picker(&self, tt_move: Move, ply: usize, depth: i32) -> Picker {
        let n = self.moves.len();
        let stage = if self.pos.in_check() { Stage::EvasionTtMove } else { Stage::TtMove };
        Picker { stage, tt_move, ply, depth, start: n, cur: n, end: n, bad_cur: n, bad_end: n, bad_captures: n, quiets: n, skip_quiets: false }
    }

    /// Move the highest-scoring move in [cur, end) to cur
    pub(crate) fn select_best(&mut self, cur: usize, end: usize) {
        let best = (cur + 1..end).fold(cur, |b, j| if self.moves[j].score > self.moves[b].score { j } else { b });
        let tmp = self.moves[cur];
        self.moves[cur] = self.moves[best];
        self.moves[best] = tmp;
    }

    pub(crate) fn next_move(&mut self, p: &mut Picker) -> Option<Move> {
        loop {
            match p.stage {
                Stage::TtMove | Stage::EvasionTtMove => {
                    p.stage = if p.stage == Stage::TtMove { Stage::MakeCaptures } else { Stage::MakeEvasions };
                    if !p.tt_move.is_none() {
                        return Some(p.tt_move);
                    }
                }
                Stage::MakeCaptures => {
                    generate(&self.pos, Gen::Captures, &mut self.moves);
                    self.score_captures(p.start);
                    p.end = self.moves.len();
                    p.stage = Stage::GoodCaptures;
                }
                Stage::GoodCaptures => {
                    if p.cur == p.end {
                        p.stage = Stage::MakeQuiets;
                        continue;
                    }
                    self.select_best(p.cur, p.end);
                    let sm = self.moves[p.cur];
                    p.cur += 1;
                    if sm.mv == p.tt_move {
                        continue;
                    }
                    if self.pos.see_ge(sm.mv, -sm.score / 18) {
                        return Some(sm.mv);
                    }
                    // Bad captures are packed into slots of already yielded moves and yielded later
                    self.moves[p.bad_end] = sm;
                    p.bad_end += 1;
                }
                Stage::MakeQuiets => {
                    p.stage = Stage::Quiets;
                    p.bad_captures = p.bad_end;
                    p.quiets = self.moves.len();
                    if !p.skip_quiets {
                        generate(&self.pos, Gen::Quiets, &mut self.moves);
                        self.score_quiets(p.quiets, p.ply);
                        // SAFETY: p.quiets was the length before the quiet moves were added
                        partial_sort(unsafe { self.moves.as_mut_slice().get_unchecked_mut(p.quiets..) }, -3560 * p.depth);
                    }
                    p.cur = p.quiets;
                    p.end = self.moves.len();
                }
                Stage::Quiets => {
                    // Yield the quiets scoring above BAD_QUIET in order; the others are deferred until after the bad captures
                    if p.cur < p.end && !p.skip_quiets {
                        let sm = self.moves[p.cur];
                        p.cur += 1;
                        if sm.mv == p.tt_move {
                            continue;
                        }
                        if sm.score > BAD_QUIET {
                            return Some(sm.mv);
                        }
                        self.moves[p.bad_end] = sm;
                        p.bad_end += 1;
                    } else {
                        p.stage = Stage::BadMoves;
                    }
                }
                Stage::BadMoves => {
                    // Bad captures, then the deferred quiets (dropped once quiets are being skipped)
                    if p.bad_cur < if p.skip_quiets { p.bad_captures } else { p.bad_end } {
                        p.bad_cur += 1;
                        return Some(self.moves[p.bad_cur - 1].mv);
                    }
                    p.stage = Stage::Done;
                }
                Stage::MakeEvasions => {
                    generate(&self.pos, Gen::All, &mut self.moves);
                    self.score_evasions(p.start, p.ply);
                    p.end = self.moves.len();
                    p.stage = Stage::Evasions;
                }
                Stage::Evasions => {
                    if p.cur == p.end {
                        p.stage = Stage::Done;
                        continue;
                    }
                    self.select_best(p.cur, p.end);
                    let m = self.moves[p.cur].mv;
                    p.cur += 1;
                    if m != p.tt_move {
                        return Some(m);
                    }
                }
                Stage::Done => return None,
            }
        }
    }

    /// Captures: capture history + value of the captured piece
    pub(crate) fn score_captures(&mut self, from: usize) {
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            self.moves[i].score = self.hist.capture(&self.pos, m) + 7 * VALUE[self.pos.captured_type(m)];
        }
    }

    /// Evasions: captures first (by captured piece value), the rest by main and continuation history
    pub(crate) fn score_evasions(&mut self, from: usize, ply: usize) {
        let prev = self.prev(ply);
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            let pos = &self.pos;
            self.moves[i].score = if pos.is_noisy(m) { VALUE[pos.captured_type(m)] + (1 << 28) } else { self.hist.main(pos, m) + self.hist.cont(0, &prev, pos, m) };
        }
    }

    /// Quiets: statistics (main, pawn structure, continuation, near-root) plus a bonus for checking moves
    /// and a penalty or bonus for moving into or out of squares attacked by cheaper pieces
    fn score_quiets(&mut self, from: usize, ply: usize) {
        if from == self.moves.len() {
            return;
        }
        let pos = &self.pos;
        let (us, them) = (pos.side, pos.side ^ 1);
        let rows = ContRows::new(&self.prev(ply));
        let pawn_row = History::pawn_row(pos);
        let occ = pos.occupied();
        let ek = pos.king_sq(them);
        // Attacks are taken with our king off the board, so squares behind it on a line count as attacked
        let lesser = Tbl(cheaper_attacks(pos, them, occ ^ bit(pos.king_sq(us))));
        // Per piece type, squares from which the piece gives direct check
        let (diag, ortho) = (bishop_attacks(ek, occ), rook_attacks(ek, occ));
        let checking = Tbl([0, PAWN_ATT[them * 64 + ek], KNIGHT_ATT[ek], diag, ortho, diag | ortho, 0]);
        for i in from..self.moves.len() {
            let m = self.moves[i].mv;
            let pt = type_of(pos.moved_piece(m));
            let h = &self.hist;
            let mut v = 2 * h.main(pos, m) + 2 * h.pawn(pawn_row, pos, m) + h.cont_sum(&rows, pos, m);
            if checking[pt] & bit(m.to()) != 0 && pos.see_ge(m, -75) {
                v += 16384;
            }
            v += VALUE[pt] * 20 * ((lesser[pt] & bit(m.from()) != 0) as i32 - (lesser[pt] & bit(m.to()) != 0) as i32);
            if ply < LOW_PLY {
                v += 8 * h.low_ply(ply, pos, m) / (1 + ply as i32);
            }
            self.moves[i].score = v;
        }
    }
}

/// Gather moves scoring at least limit to the front in original order, then sort that range by descending score (stable)
fn partial_sort(v: &mut [SMove], limit: i32) {
    let (p, len) = (v.as_mut_ptr(), v.len());
    let mut n = 0;
    // SAFETY: every index is below len (n <= i < len in the first loop, j <= i < n <= len in the second)
    unsafe {
        for i in 0..len {
            if (*p.add(i)).score >= limit {
                core::ptr::swap(p.add(i), p.add(n));
                n += 1;
            }
        }
        // Insertion sort: the range is short and mostly unordered scores
        for i in 1..n {
            let x = *p.add(i);
            let mut j = i;
            while j > 0 && (*p.add(j - 1)).score < x.score {
                *p.add(j) = *p.add(j - 1);
                j -= 1;
            }
            *p.add(j) = x;
        }
    }
}

/// [piece type] -> squares attacked by pieces of color `c` that are cheaper than that type
fn cheaper_attacks(pos: &Pos, c: usize, occ: u64) -> [u64; 7] {
    let pawns = pos.pieces(c, PAWN);
    let by_pawn = if c == WHITE { (pawns & !FILE_A) << 7 | (pawns & !FILE_H) << 9 } else { (pawns & !FILE_A) >> 9 | (pawns & !FILE_H) >> 7 };
    let mut by_minor = by_pawn;
    let mut b = pos.pieces(c, KNIGHT);
    while b != 0 {
        by_minor |= KNIGHT_ATT[pop(&mut b)];
    }
    let mut b = pos.pieces(c, BISHOP);
    while b != 0 {
        by_minor |= bishop_attacks(pop(&mut b), occ);
    }
    let mut by_rook = by_minor;
    let mut b = pos.pieces(c, ROOK);
    while b != 0 {
        by_rook |= rook_attacks(pop(&mut b), occ);
    }
    [0, 0, by_pawn, by_pawn, by_minor, by_rook, 0]
}
