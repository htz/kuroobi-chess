//! The position: board, making and unmaking moves, hash key, checks and pins
use crate::bb::*;
use crate::movegen::{generate, Gen, MoveList, MAX_MOVES};
use crate::types::*;
use crate::nnue::Accumulators;
use crate::util::Tbl;

/// Deepest ply the search reaches
pub const MAX_PLY: usize = 64;
/// The arena ends a game as a draw after this many plies
pub const GAME_PLIES: u16 = 256;
/// States kept for unmaking moves
const STACK: usize = MAX_PLY + 8;
/// Keys of the positions since the start of the game (for repetitions): the game's 256 plies plus the search
const HISTORY: usize = 256 + STACK;

/// What a move cannot restore by itself
#[derive(Clone, Copy)]
pub struct State {
    pub key: u64,
    /// Enemy pieces giving check to the side to move
    pub checkers: u64,
    /// Pieces of the side to move that shield their king from an enemy slider
    pub pinned: u64,
    pub castle: u8,
    /// En passant square, set only when an enemy pawn attacks it (NO_SQ otherwise)
    pub ep: u8,
    /// Plies since the last pawn move or capture
    pub rule50: u8,
    /// Plies played since the start of the game
    pub game_ply: u16,
    /// The piece the last move captured (0 if none)
    pub captured: u8,
    /// Plies since the last null move (repetitions are not searched for beyond it)
    pub plies_from_null: u8,
    /// Plies back to the previous occurrence of this position (0 if none), negative if that one was a repetition too
    pub repetition: i8,
    /// The move that led here (NONE at the start and after a null move)
    pub last: Move,
    /// Key of the pawns only
    pub pawn_key: u64,
}

pub struct Pos {
    /// [piece type]
    pub by_type: Tbl<u64, 7>,
    /// [color]
    pub by_color: Tbl<u64, 2>,
    pub board: Tbl<u8, 64>,
    pub side: usize,
    st: Tbl<State, STACK>,
    sp: usize,
    hist: Tbl<u64, HISTORY>,
    hist_rep: Tbl<i8, HISTORY>,
    hist_len: usize,
    /// Hidden-layer values of the evaluation, along the moves made
    pub nnue: Accumulators,
}

/// Piece values for exchanges and pruning margins, by piece type
pub const VALUE: Tbl<i32, 7> = Tbl([0, 208, 781, 825, 1276, 2538, 0]);

/// Castling rights that survive a move from or to the square
static CASTLE_KEEP: Tbl<u8, 64> = {
    let mut t = [15; 64];
    t[0] = 15 & !WHITE_OOO;
    t[4] = 15 & !(WHITE_OO | WHITE_OOO);
    t[7] = 15 & !WHITE_OO;
    t[56] = 15 & !BLACK_OOO;
    t[60] = 15 & !(BLACK_OO | BLACK_OOO);
    t[63] = 15 & !BLACK_OO;
    Tbl(t)
};

#[inline(always)]
fn zob(pc: u8, sq: usize) -> u64 {
    ZOB_PIECE[pc as usize * 64 + sq]
}

/// Reversible moves (a piece other than a pawn between two squares it connects on an empty board), found by the
/// change they make to the hash key: piece << 12 | from << 6 | to, in an open-addressed table indexed by the key's top bits
const REV_BITS: u32 = 13;
static mut REV_MOVES: [u16; 1 << REV_BITS] = [0; 1 << REV_BITS];
static REV_INIT: std::sync::Once = std::sync::Once::new();

#[inline(always)]
fn rev_key(packed: u16) -> u64 {
    let (pc, s1, s2) = ((packed >> 12) as u8, (packed >> 6) as usize & 63, packed as usize & 63);
    zob(pc, s1) ^ zob(pc, s2) ^ ZOB_SIDE
}

fn rev_init() {
    REV_INIT.call_once(|| {
        // SAFETY: runs once, before any position exists
        let t = unsafe { &mut *core::ptr::addr_of_mut!(REV_MOVES) };
        for color in [WHITE, BLACK] {
            for pt in KNIGHT..=KING {
                for s1 in 0..64 {
                    let mut targets = match pt {
                        KNIGHT => KNIGHT_ATT[s1],
                        BISHOP => bishop_attacks(s1, 0),
                        ROOK => rook_attacks(s1, 0),
                        QUEEN => bishop_attacks(s1, 0) | rook_attacks(s1, 0),
                        _ => KING_ATT[s1],
                    } & (!0u64 << s1);
                    while targets != 0 {
                        let s2 = pop(&mut targets);
                        let packed = (make_piece(color, pt) as u16) << 12 | (s1 as u16) << 6 | s2 as u16;
                        let mut i = (rev_key(packed) >> (64 - REV_BITS)) as usize;
                        while t[i] != 0 {
                            i = (i + 1) & ((1 << REV_BITS) - 1);
                        }
                        t[i] = packed;
                    }
                }
            }
        }
    });
}

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Pos {
    /// Frees the evaluation's storage. The position must not be evaluated or searched afterwards: it is only
    /// replaced, and its replacement can then be built in the memory this one held
    pub fn release(&mut self) {
        self.nnue = Accumulators::released();
    }

    /// Plies left before the 50-move rule or the length limit of the game ends it as a draw
    #[inline]
    pub fn plies_left(&self) -> i32 {
        let st = self.state();
        (100 - st.rule50 as i32).min(GAME_PLIES as i32 - st.game_ply as i32)
    }

    pub fn start() -> Pos {
        Pos::from_fen(START_FEN).unwrap()
    }

    /// True if the side to move has a move that repeats an earlier position: such a position is worth at least a draw.
    /// `ply` is the distance from the root; before the root only a position that already occurred twice counts
    pub fn upcoming_repetition(&self, ply: usize) -> bool {
        let st = self.state();
        let n = self.hist_len - 1;
        let end = (st.rule50.min(st.plies_from_null) as usize).min(n);
        if end < 3 {
            return false;
        }
        let key = st.key;
        let occ = self.occupied();
        // XOR of the key changes made by the opponent's moves in between: zero when they cancel out
        let mut other = key ^ self.hist[n - 1] ^ ZOB_SIDE;
        let mut i = 3;
        while i <= end {
            other ^= self.hist[n - i + 1] ^ self.hist[n - i] ^ ZOB_SIDE;
            if other == 0 {
                let move_key = key ^ self.hist[n - i];
                let mut j = (move_key >> (64 - REV_BITS)) as usize;
                loop {
                    // SAFETY: j < table size; the table is filled before any position exists
                    let packed = unsafe { *(core::ptr::addr_of!(REV_MOVES) as *const u16).add(j) };
                    if packed == 0 {
                        break;
                    }
                    if rev_key(packed) == move_key {
                        let (pc, s1, s2) = ((packed >> 12) as u8, (packed >> 6) as usize & 63, packed as usize & 63);
                        let ours = (self.board[s1] == pc && self.board[s2] == 0) || (self.board[s2] == pc && self.board[s1] == 0);
                        if ours && color_of(pc) == self.side && between(s1, s2) & occ == 0 && (ply > i || self.hist_rep[n - i] != 0) {
                            return true;
                        }
                        break;
                    }
                    j = (j + 1) & ((1 << REV_BITS) - 1);
                }
            }
            i += 2;
        }
        false
    }

    pub fn from_fen(fen: &str) -> Option<Pos> {
        rev_init();
        let mut p = Pos {
            by_type: Tbl([0; 7]),
            by_color: Tbl([0; 2]),
            board: Tbl([0; 64]),
            side: WHITE,
            // SAFETY: all zeros is a valid State; only st[0] is read before being written, and `fill` sets it
            st: unsafe { core::mem::zeroed() },
            sp: 0,
            hist: Tbl([0; HISTORY]),
            hist_rep: Tbl([0; HISTORY]),
            hist_len: 0,
            nnue: Accumulators::empty(),
        };
        p.fill(fen)?;
        Some(p)
    }

    /// Sets up an empty position from a FEN. Kept out of from_fen so that the failure paths do not each dispose of a position
    #[inline(never)]
    fn fill(&mut self, fen: &str) -> Option<()> {
        let p = self;
        let mut f = fen.split_whitespace();
        let (board, side) = (f.next()?, f.next()?);
        p.side = (side == "b") as usize;
        let (mut file, mut rank) = (0usize, 7usize);
        for c in board.bytes() {
            match c {
                b'/' => {
                    rank = rank.checked_sub(1)?;
                    file = 0;
                }
                b'1'..=b'8' => file += (c - b'0') as usize,
                _ => {
                    let pt = 1 + b"pnbrqk".iter().position(|&x| x == c.to_ascii_lowercase())?;
                    if file > 7 {
                        return None;
                    }
                    p.put(make_piece(c.is_ascii_lowercase() as usize, pt), rank * 8 + file);
                    file += 1;
                }
            }
        }
        for c in [WHITE, BLACK] {
            if p.pieces(c, KING).count_ones() != 1 {
                return None;
            }
        }
        let mut st = p.st[0];
        st.ep = NO_SQ;
        // Keep only the castling rights whose king and rook are on their squares
        let has = |sq: usize, c: usize, pt: usize| p.board[sq] == make_piece(c, pt);
        for c in f.next().unwrap_or("-").bytes() {
            st.castle |= match c {
                b'K' if has(4, WHITE, KING) && has(7, WHITE, ROOK) => WHITE_OO,
                b'Q' if has(4, WHITE, KING) && has(0, WHITE, ROOK) => WHITE_OOO,
                b'k' if has(60, BLACK, KING) && has(63, BLACK, ROOK) => BLACK_OO,
                b'q' if has(60, BLACK, KING) && has(56, BLACK, ROOK) => BLACK_OOO,
                _ => 0,
            };
        }
        if let &[file @ b'a'..=b'h', rank @ (b'3' | b'6')] = f.next().unwrap_or("-").as_bytes() {
            let sq = (file - b'a') as usize + 8 * (rank - b'1') as usize;
            if PAWN_ATT[(p.side ^ 1) * 64 + sq] & p.pieces(p.side, PAWN) != 0 {
                st.ep = sq as u8;
            }
        }
        st.rule50 = f.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0).min(100) as u8;
        let full_move = f.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1).clamp(1, 1000);
        st.game_ply = (2 * (full_move - 1) + p.side as u32) as u16;
        p.st[0] = st;
        p.st[0].key = p.compute_key();
        p.st[0].pawn_key = p.compute_pawn_key();
        p.set_check_info();
        p.hist[0] = p.st[0].key;
        p.hist_len = 1;
        p.nnue.reset(&p.board);
        // The side that just moved must not be in check
        if p.attacked(p.king_sq(p.side ^ 1), p.side, p.occupied()) {
            return None;
        }
        Some(())
    }

    #[inline(always)]
    pub fn state(&self) -> &State {
        &self.st[self.sp]
    }
    #[inline(always)]
    pub fn key(&self) -> u64 {
        self.state().key
    }
    #[inline(always)]
    pub fn checkers(&self) -> u64 {
        self.state().checkers
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.state().checkers != 0
    }
    #[inline(always)]
    pub fn occupied(&self) -> u64 {
        self.by_color[WHITE] | self.by_color[BLACK]
    }
    #[inline(always)]
    pub fn pieces(&self, color: usize, pt: usize) -> u64 {
        self.by_color[color] & self.by_type[pt]
    }
    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        lsb(self.pieces(color, KING))
    }

    #[inline(always)]
    fn put(&mut self, pc: u8, sq: usize) {
        debug_assert!(self.board[sq] == 0 && pc != 0);
        self.board[sq] = pc;
        self.by_type[type_of(pc)] |= bit(sq);
        self.by_color[color_of(pc)] |= bit(sq);
    }
    #[inline(always)]
    fn remove(&mut self, sq: usize) {
        let pc = self.board[sq];
        debug_assert!(pc != 0);
        self.board[sq] = 0;
        self.by_type[type_of(pc)] ^= bit(sq);
        self.by_color[color_of(pc)] ^= bit(sq);
    }

    /// The key computed from scratch (the incremental one must agree)
    pub fn compute_key(&self) -> u64 {
        let st = self.state();
        let mut key = if self.side == BLACK { ZOB_SIDE } else { 0 } ^ ZOB_CASTLE[st.castle as usize];
        if st.ep != NO_SQ {
            key ^= ZOB_EP[st.ep as usize & 7];
        }
        for sq in 0..64 {
            if self.board[sq] != 0 {
                key ^= zob(self.board[sq], sq);
            }
        }
        key
    }

    pub fn compute_pawn_key(&self) -> u64 {
        let mut key = 0;
        let mut b = self.by_type[PAWN];
        while b != 0 {
            let sq = pop(&mut b);
            key ^= zob(self.board[sq], sq);
        }
        key
    }

    /// Pieces of both colors that attack `sq`, with `occ` as the occupied squares
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let queens = self.by_type[QUEEN];
        (PAWN_ATT[BLACK * 64 + sq] & self.pieces(WHITE, PAWN))
            | (PAWN_ATT[WHITE * 64 + sq] & self.pieces(BLACK, PAWN))
            | (KNIGHT_ATT[sq] & self.by_type[KNIGHT])
            | (KING_ATT[sq] & self.by_type[KING])
            | (bishop_attacks(sq, occ) & (self.by_type[BISHOP] | queens))
            | (rook_attacks(sq, occ) & (self.by_type[ROOK] | queens))
    }

    /// Does a piece of color `by` attack `sq`, with `occ` as the occupied squares?
    #[inline]
    pub fn attacked(&self, sq: usize, by: usize, occ: u64) -> bool {
        let them = self.by_color[by];
        if (PAWN_ATT[(by ^ 1) * 64 + sq] & self.by_type[PAWN] | KNIGHT_ATT[sq] & self.by_type[KNIGHT] | KING_ATT[sq] & self.by_type[KING]) & them != 0 {
            return true;
        }
        let diag = (self.by_type[BISHOP] | self.by_type[QUEEN]) & them;
        if bishop_lines(sq) & diag != 0 && bishop_attacks(sq, occ) & diag != 0 {
            return true;
        }
        let ortho = (self.by_type[ROOK] | self.by_type[QUEEN]) & them;
        rook_lines(sq) & ortho != 0 && rook_attacks(sq, occ) & ortho != 0
    }

    /// Sets the checkers and the pinned pieces of the side to move
    #[inline]
    fn set_check_info(&mut self) {
        let (us, them) = (self.side, self.side ^ 1);
        let ksq = self.king_sq(us);
        let occ = self.occupied();
        let enemy = self.by_color[them];
        let diag = (self.by_type[BISHOP] | self.by_type[QUEEN]) & enemy;
        let ortho = (self.by_type[ROOK] | self.by_type[QUEEN]) & enemy;
        let mut checkers = (PAWN_ATT[us * 64 + ksq] & self.by_type[PAWN] | KNIGHT_ATT[ksq] & self.by_type[KNIGHT]) & enemy;
        let mut pinned = 0;
        // Sliders on a line with the king: a check if nothing stands between, a pin if exactly one piece of ours does
        let mut snipers = bishop_lines(ksq) & diag | rook_lines(ksq) & ortho;
        while snipers != 0 {
            let s = pop(&mut snipers);
            let b = between(ksq, s) & occ;
            if b == 0 {
                checkers |= bit(s);
            } else if !more_than_one(b) {
                pinned |= b & self.by_color[us];
            }
        }
        let st = &mut self.st[self.sp];
        st.checkers = checkers;
        st.pinned = pinned;
    }

    pub fn do_move(&mut self, m: Move) {
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let pc = self.board[from];
        debug_assert!(pc != 0 && color_of(pc) == us);
        self.nnue.push(m, &self.board, us, [self.king_sq(WHITE), self.king_sq(BLACK)]);
        let mut st = self.st[self.sp];
        let mut key = st.key ^ ZOB_SIDE;
        if st.ep != NO_SQ {
            key ^= ZOB_EP[st.ep as usize & 7];
            st.ep = NO_SQ;
        }
        st.rule50 += 1;
        st.game_ply = st.game_ply.saturating_add(1);
        // An en passant capture takes the pawn behind the target square
        let cap_sq = if kind == EN_PASSANT { to ^ 8 } else { to };
        let cap = self.board[cap_sq];
        if cap != 0 {
            debug_assert!(color_of(cap) == them && type_of(cap) != KING);
            self.remove(cap_sq);
            key ^= zob(cap, cap_sq);
            if type_of(cap) == PAWN {
                st.pawn_key ^= zob(cap, cap_sq);
            }
            st.rule50 = 0;
        }
        st.captured = cap;
        self.remove(from);
        let placed = if kind == PROMOTION { make_piece(us, m.promoted()) } else { pc };
        self.put(placed, to);
        key ^= zob(pc, from) ^ zob(placed, to);
        if kind == CASTLING {
            let (rook_from, rook_to) = if to > from { (to + 1, to - 1) } else { (to - 2, to + 1) };
            let rook = self.board[rook_from];
            self.remove(rook_from);
            self.put(rook, rook_to);
            key ^= zob(rook, rook_from) ^ zob(rook, rook_to);
        }
        if type_of(pc) == PAWN {
            st.rule50 = 0;
            st.pawn_key ^= zob(pc, from) ^ if kind == PROMOTION { 0 } else { zob(pc, to) };
            if from ^ to == 16 {
                let ep = (from + to) / 2;
                if PAWN_ATT[us * 64 + ep] & self.pieces(them, PAWN) != 0 {
                    st.ep = ep as u8;
                    key ^= ZOB_EP[ep & 7];
                }
            }
        }
        let castle = st.castle & CASTLE_KEEP[from] & CASTLE_KEEP[to];
        if castle != st.castle {
            key ^= ZOB_CASTLE[st.castle as usize] ^ ZOB_CASTLE[castle as usize];
            st.castle = castle;
        }
        st.key = key;
        st.last = m;
        st.plies_from_null = st.plies_from_null.saturating_add(1);
        // The nearest earlier occurrence of this position, among those the 50-move counter and null moves allow
        st.repetition = 0;
        let n = self.hist_len;
        let end = (st.rule50.min(st.plies_from_null) as usize).min(n);
        let mut i = 4;
        while i <= end {
            if self.hist[n - i] == key {
                st.repetition = if self.hist_rep[n - i] != 0 { -(i as i8) } else { i as i8 };
                break;
            }
            i += 2;
        }
        self.side = them;
        self.sp += 1;
        self.st[self.sp] = st;
        self.set_check_info();
        self.hist[n] = key;
        self.hist_rep[n] = st.repetition;
        self.hist_len = n + 1;
    }

    /// Passes the move (only when not in check)
    pub fn do_null(&mut self) {
        debug_assert!(!self.in_check());
        self.nnue.push_same();
        let mut st = self.st[self.sp];
        st.key ^= ZOB_SIDE;
        if st.ep != NO_SQ {
            st.key ^= ZOB_EP[st.ep as usize & 7];
            st.ep = NO_SQ;
        }
        st.rule50 += 1;
        st.game_ply = st.game_ply.saturating_add(1);
        st.plies_from_null = 0;
        st.repetition = 0;
        st.captured = 0;
        st.last = Move::NONE;
        self.side ^= 1;
        self.sp += 1;
        self.st[self.sp] = st;
        self.set_check_info();
        self.hist[self.hist_len] = st.key;
        self.hist_rep[self.hist_len] = 0;
        self.hist_len += 1;
    }

    pub fn undo_null(&mut self) {
        self.nnue.pop();
        self.side ^= 1;
        self.sp -= 1;
        self.hist_len -= 1;
    }

    /// Drawn by the 50-move rule, by repetition (once inside the search tree, or twice counting the game), or because
    /// neither side has the material to mate
    pub fn is_draw(&self, ply: usize) -> bool {
        let st = self.state();
        if (st.rule50 >= 100 || st.game_ply >= GAME_PLIES) && (st.checkers == 0 || !self.legal_moves().is_empty()) {
            return true;
        }
        if st.repetition != 0 && (st.repetition as i32) < ply as i32 {
            return true;
        }
        self.insufficient_material()
    }

    /// King against king, with one knight, or with bishops that all stand on squares of one color
    pub fn insufficient_material(&self) -> bool {
        if self.by_type[PAWN] | self.by_type[ROOK] | self.by_type[QUEEN] != 0 {
            return false;
        }
        const DARK: u64 = 0xAA55_AA55_AA55_AA55;
        let (n, b) = (self.by_type[KNIGHT], self.by_type[BISHOP]);
        if n == 0 { b & DARK == 0 || b & !DARK == 0 } else { b == 0 && !more_than_one(n) }
    }

    /// Does the side to move have a piece other than pawns and the king?
    #[inline(always)]
    pub fn has_non_pawn(&self, color: usize) -> bool {
        self.by_color[color] & !(self.by_type[PAWN] | self.by_type[KING]) != 0
    }

    #[inline(always)]
    pub fn is_capture(&self, m: Move) -> bool {
        self.board[m.to()] != 0 || m.kind() == EN_PASSANT
    }
    /// Type of the piece `m` captures (0 if none)
    #[inline(always)]
    pub fn captured_type(&self, m: Move) -> usize {
        if m.kind() == EN_PASSANT { PAWN } else { type_of(self.board[m.to()]) }
    }
    /// A capture or a promotion to a queen: the moves generated as Gen::Captures
    #[inline(always)]
    pub fn is_noisy(&self, m: Move) -> bool {
        self.is_capture(m) || (m.kind() == PROMOTION && m.promoted() == QUEEN)
    }
    #[inline(always)]
    pub fn moved_piece(&self, m: Move) -> u8 {
        self.board[m.from()]
    }

    /// Is the move legal here? `m` may be any 16 bits (a move from the transposition table of another position)
    pub fn is_legal(&self, m: Move) -> bool {
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to) = (m.from(), m.to());
        let pc = self.board[from];
        if pc == 0 || color_of(pc) != us || self.by_color[us] & bit(to) != 0 {
            return false;
        }
        // Castling, en passant and promotions are rare: look them up among the generated moves
        if m.kind() != NORMAL {
            return self.legal_moves().iter().any(|x| x.mv == m);
        }
        if m.0 >> 12 != 0 {
            return false;
        }
        let st = self.state();
        let occ = self.occupied();
        let ksq = self.king_sq(us);
        let pt = type_of(pc);
        if pt == KING {
            return KING_ATT[from] & bit(to) != 0 && !self.attacked(to, them, occ ^ bit(from));
        }
        let reaches = match pt {
            PAWN => {
                if bit(to) & (RANK_1 | RANK_8) != 0 {
                    return false;
                }
                let up = if us == WHITE { from + 8 } else { from.wrapping_sub(8) };
                if self.board[to] != 0 {
                    PAWN_ATT[us * 64 + from] & bit(to) != 0
                } else {
                    to == up || (from >> 3 == if us == WHITE { 1 } else { 6 } && to == (if us == WHITE { from + 16 } else { from - 16 }) && self.board[up] == 0)
                }
            }
            KNIGHT => KNIGHT_ATT[from] & bit(to) != 0,
            BISHOP => bishop_attacks(from, occ) & bit(to) != 0,
            ROOK => rook_attacks(from, occ) & bit(to) != 0,
            _ => (bishop_attacks(from, occ) | rook_attacks(from, occ)) & bit(to) != 0,
        };
        if !reaches {
            return false;
        }
        if st.checkers != 0 && (more_than_one(st.checkers) || (between(ksq, lsb(st.checkers)) | st.checkers) & bit(to) == 0) {
            return false;
        }
        st.pinned & bit(from) == 0 || line(ksq, from) & bit(to) != 0
    }

    /// Does the (legal) move give check?
    pub fn gives_check(&self, m: Move) -> bool {
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let ek = self.king_sq(them);
        let mut occ = self.occupied() ^ bit(from) | bit(to);
        let pt = if kind == PROMOTION { m.promoted() } else { type_of(self.board[from]) };
        let direct = match pt {
            PAWN => PAWN_ATT[them * 64 + ek] & bit(to) != 0,
            KNIGHT => KNIGHT_ATT[ek] & bit(to) != 0,
            BISHOP => bishop_lines(ek) & bit(to) != 0 && bishop_attacks(ek, occ) & bit(to) != 0,
            ROOK => rook_lines(ek) & bit(to) != 0 && rook_attacks(ek, occ) & bit(to) != 0,
            QUEEN => (bishop_lines(ek) | rook_lines(ek)) & bit(to) != 0 && (bishop_attacks(ek, occ) | rook_attacks(ek, occ)) & bit(to) != 0,
            _ => false,
        };
        if direct {
            return true;
        }
        // A check uncovered by the squares this move empties, or by the castled rook
        let mut rooks = self.by_type[ROOK];
        let mut own = self.by_color[us] & !bit(from);
        if kind == EN_PASSANT {
            occ ^= bit(to ^ 8);
        } else if kind == CASTLING {
            let (rook_from, rook_to) = if to > from { (to + 1, to - 1) } else { (to - 2, to + 1) };
            occ ^= bit(rook_from) | bit(rook_to);
            rooks ^= bit(rook_from) | bit(rook_to);
            own ^= bit(rook_from) | bit(rook_to);
        } else if line(ek, from) == 0 || line(ek, from) & bit(to) != 0 {
            return false;
        }
        let diag = (self.by_type[BISHOP] | self.by_type[QUEEN]) & own;
        let ortho = (rooks | self.by_type[QUEEN]) & own;
        (bishop_lines(ek) & diag != 0 && bishop_attacks(ek, occ) & diag != 0) || (rook_lines(ek) & ortho != 0 && rook_attacks(ek, occ) & ortho != 0)
    }

    /// Does the exchange started by `m` on its target square gain at least `threshold`?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        if m.kind() != NORMAL {
            return 0 >= threshold;
        }
        let (from, to) = (m.from(), m.to());
        let mut swap = VALUE[type_of(self.board[to])] - threshold;
        if swap < 0 {
            return false;
        }
        swap = VALUE[type_of(self.board[from])] - swap;
        if swap <= 0 {
            return true;
        }
        let mut occ = self.occupied() ^ bit(from) ^ bit(to);
        let mut stm = self.side;
        let mut attackers = self.attackers_to(to, occ);
        let diag = self.by_type[BISHOP] | self.by_type[QUEEN];
        let ortho = self.by_type[ROOK] | self.by_type[QUEEN];
        let mut res = true;
        loop {
            stm ^= 1;
            attackers &= occ;
            let mine = attackers & self.by_color[stm];
            if mine == 0 {
                break;
            }
            res = !res;
            // Capture with the least valuable piece, then add the sliders it uncovers
            let mut pt = PAWN;
            while pt < KING && mine & self.by_type[pt] == 0 {
                pt += 1;
            }
            if pt == KING {
                return if attackers & !self.by_color[stm] != 0 { !res } else { res };
            }
            swap = VALUE[pt] - swap;
            if swap < res as i32 {
                break;
            }
            let b = mine & self.by_type[pt];
            occ ^= b & b.wrapping_neg();
            if pt == PAWN || pt == BISHOP || pt == QUEEN {
                attackers |= bishop_attacks(to, occ) & diag;
            }
            if pt == ROOK || pt == QUEEN {
                attackers |= rook_attacks(to, occ) & ortho;
            }
        }
        res
    }

    pub fn undo_move(&mut self, m: Move) {
        self.nnue.pop();
        self.side ^= 1;
        let us = self.side;
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let cap = self.st[self.sp].captured;
        self.sp -= 1;
        self.hist_len -= 1;
        if kind == CASTLING {
            let (rook_from, rook_to) = if to > from { (to + 1, to - 1) } else { (to - 2, to + 1) };
            let rook = self.board[rook_to];
            self.remove(rook_to);
            self.put(rook, rook_from);
        }
        let placed = self.board[to];
        self.remove(to);
        self.put(if kind == PROMOTION { make_piece(us, PAWN) } else { placed }, from);
        if cap != 0 {
            self.put(cap, if kind == EN_PASSANT { to ^ 8 } else { to });
        }
    }

    /// Call after a move of the game itself (one that is never unmade): frees the state stack for the search
    pub fn keep_last(&mut self) {
        self.nnue.keep_last();
        self.st[0] = self.st[self.sp];
        self.sp = 0;
        // A game is at most 256 plies; a longer one keeps only what the 50-move counter can still reach
        if self.hist_len > 256 {
            let keep = 128;
            for i in 0..keep {
                self.hist[i] = self.hist[self.hist_len - keep + i];
                self.hist_rep[i] = self.hist_rep[self.hist_len - keep + i];
            }
            self.hist_len = keep;
        }
    }

    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new(MAX_MOVES);
        generate(self, Gen::All, &mut list);
        list
    }

    /// The legal move written `s` in UCI notation
    pub fn parse_uci(&self, s: &str) -> Option<Move> {
        let b = s.as_bytes();
        if b.len() < 4 {
            return None;
        }
        let sq = |f: u8, r: u8| ((b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r)).then(|| (f - b'a') as usize + 8 * (r - b'1') as usize);
        let (from, to) = (sq(b[0], b[1])?, sq(b[2], b[3])?);
        let promo = match b.get(4) {
            Some(&c) => KNIGHT + b"nbrq".iter().position(|&x| x == c)?,
            None => 0,
        };
        self.legal_moves().iter().map(|s| s.mv).find(|m| m.from() == from && m.to() == to && (if m.kind() == PROMOTION { m.promoted() } else { 0 }) == promo)
    }

    /// Number of leaf positions `depth` plies ahead
    pub fn perft(&mut self, depth: u32) -> u64 {
        let list = self.legal_moves();
        if depth <= 1 {
            return if depth == 0 { 1 } else { list.len() as u64 };
        }
        let mut n = 0;
        for s in list.iter() {
            self.do_move(s.mv);
            n += self.perft(depth - 1);
            self.undo_move(s.mv);
        }
        n
    }
}
