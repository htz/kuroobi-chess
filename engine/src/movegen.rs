//! Move generation. Every generated move is legal
use crate::bb::*;
use crate::pos::Pos;
use crate::types::*;
/// No position has more legal moves than this
pub const MAX_MOVES: usize = 220;

/// A move with its ordering score
#[derive(Clone, Copy, Default)]
pub struct SMove {
    pub mv: Move,
    pub score: i32,
}

/// A stack of moves with a fixed capacity. The search keeps the moves of all its nodes in one of these
pub struct MoveList {
    m: Box<[SMove]>,
    n: usize,
}

impl MoveList {
    pub fn new(capacity: usize) -> MoveList {
        MoveList { m: vec![SMove::default(); capacity].into_boxed_slice(), n: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.n < self.m.len());
        // SAFETY: the caller leaves room for MAX_MOVES moves before generating
        unsafe { *self.m.get_unchecked_mut(self.n) = SMove { mv, score: 0 } };
        self.n += 1;
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.n
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    /// Room left
    #[inline(always)]
    pub fn room(&self) -> usize {
        self.m.len() - self.n
    }
    #[inline(always)]
    pub fn truncate(&mut self, n: usize) {
        debug_assert!(n <= self.n);
        self.n = n;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[SMove] {
        // SAFETY: n <= capacity
        unsafe { self.m.get_unchecked(..self.n) }
    }
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [SMove] {
        // SAFETY: n <= capacity
        unsafe { self.m.get_unchecked_mut(..self.n) }
    }
    #[inline(always)]
    pub fn iter(&self) -> core::slice::Iter<'_, SMove> {
        self.as_slice().iter()
    }
}

impl core::ops::Index<usize> for MoveList {
    type Output = SMove;
    #[inline(always)]
    fn index(&self, i: usize) -> &SMove {
        debug_assert!(i < self.m.len());
        // SAFETY: the caller guarantees i < capacity
        unsafe { self.m.get_unchecked(i) }
    }
}
impl core::ops::IndexMut<usize> for MoveList {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut SMove {
        debug_assert!(i < self.m.len());
        // SAFETY: the caller guarantees i < capacity
        unsafe { self.m.get_unchecked_mut(i) }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Gen {
    /// Captures, en passant and queen promotions
    Captures,
    /// The rest: moves to empty squares, castling, and promotions to less than a queen without a capture
    Quiets,
    All,
}

/// Appends the legal moves of the kind. In check they are the evasions of that kind
pub fn generate(p: &Pos, kind: Gen, list: &mut MoveList) {
    let (us, them) = (p.side, p.side ^ 1);
    let st = p.state();
    let occ = p.occupied();
    let (own, enemy) = (p.by_color[us], p.by_color[them]);
    let ksq = p.king_sq(us);
    let (checkers, pinned) = (st.checkers, st.pinned);
    let wanted = match kind {
        Gen::Captures => enemy,
        Gen::Quiets => !occ,
        Gen::All => !own,
    };

    // King moves: the target must not be attacked once the king has left its square
    let mut b = KING_ATT[ksq] & wanted;
    while b != 0 {
        let to = pop(&mut b);
        if !p.attacked(to, them, occ ^ bit(ksq)) {
            list.push(Move::new(ksq, to));
        }
    }
    if more_than_one(checkers) {
        return;
    }
    // In check, the other pieces must capture the checker or step between it and the king
    let evasion = if checkers != 0 { between(ksq, lsb(checkers)) | checkers } else { !0 };
    let target = wanted & evasion;

    // Castling
    if kind != Gen::Captures && checkers == 0 {
        let base = us * 56;
        let rights = st.castle >> (us * 2);
        if rights & WHITE_OO != 0 && occ & (0x60u64 << base) == 0 && !p.attacked(base + 5, them, occ) && !p.attacked(base + 6, them, occ) {
            list.push(Move::with_kind(ksq, base + 6, CASTLING));
        }
        if rights & WHITE_OOO != 0 && occ & (0x0Eu64 << base) == 0 && !p.attacked(base + 3, them, occ) && !p.attacked(base + 2, them, occ) {
            list.push(Move::with_kind(ksq, base + 2, CASTLING));
        }
    }

    // A pinned piece may only move along the line through its king
    let free = |from: usize, to: usize| pinned & bit(from) == 0 || line(ksq, from) & bit(to) != 0;

    // Pawns
    let pawns = p.pieces(us, PAWN);
    let (last, third) = if us == WHITE { (RANK_8, RANK_3) } else { (RANK_1, RANK_6) };
    // Square a pawn came from, given where it arrived and how far it moved (in white's direction)
    let back = |to: usize, d: usize| if us == WHITE { to - d } else { to + d };
    let up = |b: u64| if us == WHITE { b << 8 } else { b >> 8 };
    let single = up(pawns) & !occ;
    let double = up(single & third) & !occ & evasion;
    let single = single & evasion;
    let queens = kind != Gen::Quiets;
    let quiets = kind != Gen::Captures;
    let captures = kind != Gen::Quiets;
    let mut b = single & last;
    while b != 0 {
        let to = pop(&mut b);
        let from = back(to, 8);
        if free(from, to) {
            if queens {
                list.push(Move::promotion(from, to, QUEEN));
            }
            if quiets {
                list.push(Move::promotion(from, to, ROOK));
                list.push(Move::promotion(from, to, BISHOP));
                list.push(Move::promotion(from, to, KNIGHT));
            }
        }
    }
    if quiets {
        let mut b = single & !last;
        while b != 0 {
            let to = pop(&mut b);
            let from = back(to, 8);
            if free(from, to) {
                list.push(Move::new(from, to));
            }
        }
        let mut b = double;
        while b != 0 {
            let to = pop(&mut b);
            let from = back(to, 16);
            if free(from, to) {
                list.push(Move::new(from, to));
            }
        }
    }
    if captures {
        // Toward the a-file (7 squares up for white) and toward the h-file (9)
        for (d, edge) in [(if us == WHITE { 7 } else { 9 }, FILE_A), (if us == WHITE { 9 } else { 7 }, FILE_H)] {
            let shifted = if us == WHITE { (pawns & !edge) << d } else { (pawns & !edge) >> d };
            let mut b = shifted & enemy & evasion;
            while b != 0 {
                let to = pop(&mut b);
                let from = back(to, d);
                if free(from, to) {
                    if bit(to) & last != 0 {
                        list.push(Move::promotion(from, to, QUEEN));
                        list.push(Move::promotion(from, to, ROOK));
                        list.push(Move::promotion(from, to, BISHOP));
                        list.push(Move::promotion(from, to, KNIGHT));
                    } else {
                        list.push(Move::new(from, to));
                    }
                }
            }
        }
        if st.ep != NO_SQ {
            let to = st.ep as usize;
            let cap_sq = to ^ 8;
            // In check, taking en passant helps only if it removes the checker or blocks the line
            if checkers == 0 || checkers == bit(cap_sq) || evasion & bit(to) != 0 {
                let mut b = PAWN_ATT[them * 64 + to] & pawns;
                while b != 0 {
                    let from = pop(&mut b);
                    // Two pawns leave their squares at once, so look at the lines to the king afresh
                    let after = occ ^ bit(from) ^ bit(cap_sq) | bit(to);
                    let diag = (p.by_type[BISHOP] | p.by_type[QUEEN]) & enemy;
                    let ortho = (p.by_type[ROOK] | p.by_type[QUEEN]) & enemy;
                    if bishop_attacks(ksq, after) & diag == 0 && rook_attacks(ksq, after) & ortho == 0 {
                        list.push(Move::with_kind(from, to, EN_PASSANT));
                    }
                }
            }
        }
    }

    // Knights (a pinned knight cannot move)
    let mut b = p.pieces(us, KNIGHT) & !pinned;
    while b != 0 {
        let from = pop(&mut b);
        let mut a = KNIGHT_ATT[from] & target;
        while a != 0 {
            list.push(Move::new(from, pop(&mut a)));
        }
    }
    // Bishops, rooks and queens
    let queens = p.by_type[QUEEN];
    for diagonal in [true, false] {
        let mut b = (if diagonal { p.by_type[BISHOP] } else { p.by_type[ROOK] } | queens) & own;
        while b != 0 {
            let from = pop(&mut b);
            let mut a = if diagonal { bishop_attacks(from, occ) } else { rook_attacks(from, occ) } & target;
            if pinned & bit(from) != 0 {
                a &= line(ksq, from);
            }
            while a != 0 {
                list.push(Move::new(from, pop(&mut a)));
            }
        }
    }
}
