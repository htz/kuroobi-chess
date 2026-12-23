//! Move statistics (for ordering and pruning) and static evaluation correction.
//! The tables are small because memory is charged for: continuation statistics are hashed into fixed-size tables
use crate::pos::Pos;
use crate::types::*;
use crate::util::UVec;

/// Piece (with color) x destination
const PIECE_TO: usize = 16 * 64;
const CONT_BITS: u32 = 12;
const CONT_SIZE: usize = 1 << CONT_BITS;
/// Continuation history value when there is no previous move (before the root or after a null move)
pub const CONT_NONE: i32 = -553;
const PAWN_ROWS: u32 = 4;
const CORR_BITS: u32 = 10;
pub const LOW_PLY: usize = 5;

#[inline(always)]
pub fn gravity(v: i32, bonus: i32, limit: i32) -> i32 {
    let b = bonus.clamp(-limit, limit);
    v + b - v * b.abs() / limit
}
#[inline(always)]
fn piece_to(pos: &Pos, m: Move) -> usize {
    pos.moved_piece(m) as usize * 64 + m.to()
}

/// Moves 1, 2, 3, 4 and 6 plies back (piece and destination). None if absent
pub type Prev = [Option<u16>; 5];
const PREV_PLIES: [usize; 5] = [1, 2, 3, 4, 6];
/// Key of the move about to be played
pub fn prev_key(pos: &Pos, m: Move) -> Option<u16> {
    Some(piece_to(pos, m) as u16)
}
const CONT_MUL: u32 = 0x9E37_79B1;
#[inline(always)]
fn cont_slot(t: usize, prev: u16, pt: usize) -> usize {
    let x = (prev as u32 * PIECE_TO as u32 + pt as u32).wrapping_mul(CONT_MUL);
    t * CONT_SIZE + (x >> (32 - CONT_BITS)) as usize
}

/// Table row per previous move, for looking up the continuation history of many moves at one node
/// ((prev * N + move) * C = prev * N * C + move * C, so the previous-move part is premultiplied)
pub struct ContRows {
    rows: [(usize, u32); 5],
    n: usize,
}
impl ContRows {
    pub fn new(prev: &Prev) -> ContRows {
        let mut r = ContRows { rows: [(0, 0); 5], n: 0 };
        for (t, k) in prev.iter().enumerate() {
            if let Some(k) = k {
                r.rows[r.n] = (t * CONT_SIZE, (*k as u32 * PIECE_TO as u32).wrapping_mul(CONT_MUL));
                r.n += 1;
            }
        }
        r
    }
}
#[inline(always)]
fn capture_slot(pos: &Pos, m: Move) -> usize {
    piece_to(pos, m) * 8 + pos.captured_type(m)
}

pub struct CorrSlots {
    board: [usize; 2],
    cont: Option<[usize; 3]>,
}

/// A table with every entry set to `v` (one shared loop: the tables are filled once, and inlined fills are large)
#[inline(never)]
fn filled(v: i16, n: usize) -> UVec<i16> {
    UVec(vec![v; n])
}

pub struct History {
    main: UVec<i16>,
    low_ply: UVec<i16>,
    pawn: UVec<i16>,
    cont: UVec<i16>,
    capture: UVec<i16>,
    pub tt_move: i32,
    corr: UVec<i16>,
    cont_corr: UVec<i16>,
}

impl History {
    pub fn new() -> History {
        History {
            main: filled(-5, PIECE_TO),
            low_ply: filled(105, LOW_PLY * PIECE_TO),
            pawn: filled(-1292, (1 << PAWN_ROWS) * PIECE_TO),
            cont: filled(CONT_NONE as i16, 5 * CONT_SIZE),
            capture: filled(-731, PIECE_TO * 8),
            tt_move: -40,
            corr: filled(-5, 2 << CORR_BITS),
            cont_corr: filled(5, 1 << CORR_BITS),
        }
    }
    pub fn new_search(&mut self) {
        self.main.iter_mut().for_each(|h| *h = (*h as i32 * 720 / 1024) as i16);
        self.low_ply.fill(105);
    }

    /// Pawn history row selected by the pawn structure
    pub fn pawn_row(pos: &Pos) -> usize {
        (pos.state().pawn_key >> (64 - PAWN_ROWS)) as usize * PIECE_TO
    }

    #[inline(always)]
    pub fn main(&self, pos: &Pos, m: Move) -> i32 {
        self.main[piece_to(pos, m)] as i32
    }
    #[inline(always)]
    pub fn pawn(&self, row: usize, pos: &Pos, m: Move) -> i32 {
        self.pawn[row + piece_to(pos, m)] as i32
    }
    #[inline(always)]
    pub fn low_ply(&self, ply: usize, pos: &Pos, m: Move) -> i32 {
        self.low_ply[ply * PIECE_TO + piece_to(pos, m)] as i32
    }
    #[inline(always)]
    pub fn capture(&self, pos: &Pos, m: Move) -> i32 {
        self.capture[capture_slot(pos, m)] as i32
    }
    #[inline(always)]
    pub fn cont(&self, t: usize, prev: &Prev, pos: &Pos, m: Move) -> i32 {
        prev[t].map_or(CONT_NONE, |k| self.cont[cont_slot(t, k, piece_to(pos, m))] as i32)
    }
    /// Sum of the 5 continuation histories (for ordering)
    #[inline(always)]
    pub fn cont_sum(&self, rows: &ContRows, pos: &Pos, m: Move) -> i32 {
        let mc = (piece_to(pos, m) as u32).wrapping_mul(CONT_MUL);
        let mut v = CONT_NONE * (5 - rows.n as i32);
        for &(base, kc) in &rows.rows[..rows.n] {
            v += self.cont[base + (kc.wrapping_add(mc) >> (32 - CONT_BITS)) as usize] as i32;
        }
        v
    }

    /// Updates by the key of a move (piece and destination), for moves that have already been played
    pub fn add_main_key(&mut self, key: u16, bonus: i32) {
        let h = &mut self.main[key as usize];
        *h = gravity(*h as i32, bonus, 7183) as i16;
    }
    pub fn add_pawn_key(&mut self, row: usize, key: u16, bonus: i32) {
        let h = &mut self.pawn[row + key as usize];
        *h = gravity(*h as i32, bonus, 8192) as i16;
    }
    pub fn add_capture_slot(&mut self, slot: usize, bonus: i32) {
        let h = &mut self.capture[slot];
        *h = gravity(*h as i32, bonus, 10692) as i16;
    }
    pub fn add_capture(&mut self, pos: &Pos, m: Move, bonus: i32) {
        self.add_capture_slot(capture_slot(pos, m), bonus);
    }
    /// Slot of a capture, to update it after the move has been played
    pub fn capture_slot(pos: &Pos, m: Move) -> usize {
        capture_slot(pos, m)
    }
    pub fn add_tt_move(&mut self, bonus: i32) {
        self.tt_move = gravity(self.tt_move, bonus, 8192);
    }
    /// When in check, update only the tables up to 2 plies back
    pub fn add_cont_key(&mut self, prev: &Prev, key: u16, bonus: i32, in_check: bool) {
        const W: [i32; 5] = [511, 345, 151, 257, 203];
        const MULT: [i32; 6] = [95, 98, 113, 108, 123, 119];
        let mut positive = 0;
        for t in 0..if in_check { 2 } else { 5 } {
            if let Some(k) = prev[t] {
                let h = &mut self.cont[cont_slot(t, k, key as usize)];
                positive += (*h > 0) as usize;
                let b = bonus * W[t] * MULT[positive] / 65536 + if PREV_PLIES[t] == 1 { 73 } else { 0 };
                *h = gravity(*h as i32, b, 30000) as i16;
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn add_quiet(&mut self, pos: &Pos, prev: &Prev, m: Move, bonus: i32, ply: usize, in_check: bool, pawn_row: usize) {
        let key = piece_to(pos, m) as u16;
        self.add_main_key(key, bonus);
        if ply < LOW_PLY {
            let h = &mut self.low_ply[ply * PIECE_TO + key as usize];
            *h = gravity(*h as i32, bonus * 734 / 1024, 7183) as i16;
        }
        self.add_cont_key(prev, key, bonus * 795 / 1024, in_check);
        self.add_pawn_key(pawn_row, key, bonus * if bonus > -5 { 1056 } else { 423 } / 1024);
    }

    /// Slots for the position: by pawn structure, by the other pieces, and by the last moves
    pub fn corr_slots(pos: &Pos, prev: &Prev) -> CorrSlots {
        let st = pos.state();
        let slot = |k: u64, j: usize| ((k ^ pos.side as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - CORR_BITS)) as usize * 2 + j;
        let board = [slot(st.pawn_key, 0), slot(st.key ^ st.pawn_key, 1)];
        let cont = prev[0].map(|now| {
            let slot = |k: Option<u16>| {
                let x = (k.map_or(u64::MAX, |k| k as u64)).wrapping_mul(2 * PIECE_TO as u64).wrapping_add(now as u64 + 0x51);
                (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - CORR_BITS)) as usize
            };
            [slot(prev[1]), slot(prev[3]), slot(prev[4])]
        });
        CorrSlots { board, cont }
    }
    /// Correction added to the static evaluation (scaled by 131072)
    pub fn correction(&self, s: &CorrSlots) -> i32 {
        let c = |i: usize| self.corr[s.board[i]] as i32;
        let cont = s.cont.map_or(76511, |k| 8335 * self.cont_corr[k[0]] as i32 + 8337 * self.cont_corr[k[1]] as i32 + 6237 * self.cont_corr[k[2]] as i32);
        14120 * c(0) + 2 * 12401 * c(1) + cont
    }
    pub fn add_correction(&mut self, s: &CorrSlots, bonus: i32) {
        for (j, w) in [128, 179].into_iter().enumerate() {
            let v = &mut self.corr[s.board[j]];
            *v = gravity(*v as i32, bonus * w / 128, 1024) as i16;
        }
        if let Some(k) = s.cont {
            for (j, w) in [124, 70, 32].into_iter().enumerate() {
                let v = &mut self.cont_corr[k[j]];
                *v = gravity(*v as i32, bonus * w / 128, 1024) as i16;
            }
        }
    }
}

impl Default for History {
    fn default() -> Self {
        History::new()
    }
}
