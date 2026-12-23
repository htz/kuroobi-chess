//! NNUE. Inputs: color x piece x square (768), seen from each side.
//! Per perspective: inputs -> hidden layer H, SCReLU, output layer selected by the number of pieces.
//! Only the inputs changed by each move are recorded, and applied together at evaluation time.
use crate::pos::{Pos, MAX_PLY};
use crate::types::*;
use crate::util::Tbl;

include!("unpack.rs");
/// The weights as the build script compressed them: four lengths, then the data (whose first 32 bytes are the weights' own header)
const PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/net.pack"));
const fn header(i: usize) -> usize {
    u32::from_le_bytes([PACK[i * 4], PACK[i * 4 + 1], PACK[i * 4 + 2], PACK[i * 4 + 3]]) as usize
}
/// Width of the hidden layer, taken from the embedded weights (a multiple of 8)
pub const H: usize = PACK[16 + 4] as usize + PACK[16 + 5] as usize * 256;
/// Number of sets of input weights, selected by the square of a side's own king (from the header)
const KING_BUCKETS: usize = PACK[16 + 16] as usize;
const FEATURES: usize = KING_BUCKETS * 2 * 6 * 64;
/// Maximum number of inputs changed by one move (castling: king and rook, each off and on)
const MAX_CHANGES: usize = 4;
const BUCKETS: usize = 8;
const QA: i32 = 1024;
const OUTPUT_SHIFT: u32 = 22;
/// The activation is clamp(x, 0, QA)^2 / 2^ACT_SHIFT
const ACT_SHIFT: u32 = 7;
/// The network was trained on win rates of sigmoid(centipawns / 400), so its output times 400 is in centipawns
const CP_SCALE: i64 = 4;
/// Search units per displayed pawn by material (pawn 1, minor 3, rook 5, queen 9; clamped to 17..=78).
/// The margins of the search are tuned for an evaluation in these units, where a pawn of advantage is worth
/// more units the less material is left
const PAWN_UNITS: [u16; 62] = [
    344, 341, 339, 336, 334, 332, 330, 328, 326, 324, 323, 321, 320, 319, 318, 317,
    316, 315, 314, 313, 312, 312, 311, 311, 310, 310, 309, 309, 308, 308, 308, 307,
    307, 307, 307, 306, 306, 306, 305, 305, 305, 304, 304, 303, 303, 302, 302, 301,
    300, 299, 299, 298, 297, 296, 294, 293, 292, 290, 289, 287, 285, 283,
];

/// Search units per displayed pawn in this position
#[inline]
pub fn pawn_unit(pos: &Pos) -> i32 {
    let n = |pt: usize| pos.by_type[pt].count_ones() as usize;
    let material = n(PAWN) + 3 * (n(KNIGHT) + n(BISHOP)) + 5 * n(ROOK) + 9 * n(QUEEN);
    PAWN_UNITS[material.clamp(17, 78) - 17] as i32
}

const W_OFFSET: usize = 32;
const BIAS_OFFSET: usize = W_OFFSET + FEATURES * H * 2;
const OUT_W_OFFSET: usize = BIAS_OFFSET + H * 2;
const OUT_B_OFFSET: usize = OUT_W_OFFSET + BUCKETS * 2 * H * 2;
const NET_LEN: usize = OUT_B_OFFSET + BUCKETS * 4;

/// WASM SIMD adds and subtracts i16 four at a time as a 64-bit integer sum v_i 2^(16i)
/// (64-bit addition is cheaper than adding eight i16). The hidden biases carry an extra 2^15 per lane, which keeps
/// every lane of a hidden layer non-negative, so the lanes never borrow from each other
const PACKED: bool = cfg!(all(target_arch = "wasm32", target_feature = "simd128"));

#[repr(C, align(16))]
struct Aligned<T>(T);

const _: () = assert!(header(3) == NET_LEN && H % 8 == 0 && H <= 512);
const BUF_LEN: usize = header(0);
const PACK_AT: usize = header(1);
const PACK_LEN: usize = header(2);
// Compressed weights are placed at the end and expanded forward in place at startup. The zero front part is not stored in the WASM file
static mut NET: Aligned<[u8; BUF_LEN]> = Aligned({
    let mut t = [0u8; BUF_LEN];
    let mut i = 0;
    while i < PACK_LEN {
        t[PACK_AT + i] = PACK[16 + i];
        i += 1;
    }
    t
});
static INIT: std::sync::Once = std::sync::Once::new();

/// Expands the weights. Runs once, before the first position is set up
pub fn init() {
    INIT.call_once(|| unsafe {
        let buf = &mut *core::ptr::addr_of_mut!(NET.0);
        unpack_in_place(buf, PACK_AT, PACK_LEN, NET_LEN, &mut |_, _| {});
        assert!(&buf[..4] == b"KNQ2" && buf[4] as usize + buf[5] as usize * 256 == H);
        if PACKED {
            // Input weights and hidden biases: four i16 as one 64-bit sum, the form the additions use
            for w in buf[W_OFFSET..OUT_W_OFFSET].chunks_exact_mut(8) {
                let v = (0..4).fold(0i64, |s, i| s.wrapping_add((i16::from_le_bytes([w[2 * i], w[2 * i + 1]]) as i64) << (16 * i)));
                w.copy_from_slice(&v.to_le_bytes());
            }
            // Every hidden value carries 2^15 from its bias, so no lane of the sum is ever negative and nothing is
            // borrowed between lanes: a lane is its value with the top bit flipped
            for w in buf[BIAS_OFFSET..OUT_W_OFFSET].chunks_exact_mut(8) {
                let v = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]).wrapping_add(0x8000_8000_8000_8000);
                w.copy_from_slice(&v.to_le_bytes());
            }
        }
        let out_b = &mut (*core::ptr::addr_of_mut!(OUT_B)).0;
        for i in 0..BUCKETS {
            let o = OUT_B_OFFSET + 4 * i;
            out_b[i] = i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        }
    });
}
/// The output biases. Filled in by init
static mut OUT_B: Tbl<i32, BUCKETS> = Tbl([0; BUCKETS]);

#[inline(always)]
fn weights(f: usize) -> *const i16 {
    debug_assert!(f < FEATURES);
    // SAFETY: f < FEATURES
    unsafe { (core::ptr::addr_of!(NET.0) as *const u8).add(W_OFFSET + f * H * 2) as *const i16 }
}

/// Whether the network mirrors each side's inputs left-right while its own king is on files e-h (a flag in the header)
const MIRROR: bool = PACK[16 + 24] != 0;

/// Whether a king move can change how its side sees the board (then that perspective is computed from scratch)
const KING_VIEWS: bool = MIRROR || KING_BUCKETS > 1;
const _: () = assert!(matches!(KING_BUCKETS, 1 | 2 | 4) && (MIRROR || KING_BUCKETS == 1));

/// How perspective `v` sees the board with its own king on `king`: the set of input weights times 2, plus 1 if mirrored.
/// The sets go by the king's square seen from its side and mirrored to files a-d:
/// two sets split the first rank from the rest; four split the first rank into files a-b and c-d, then the second rank, then the rest
#[inline(always)]
fn view(king: usize, v: usize) -> usize {
    let k = king ^ (v * 56);
    let flip = if MIRROR { k >> 2 & 1 } else { 0 };
    let (rank, file) = (k >> 3, (k & 7) ^ (flip * 7));
    let set = match KING_BUCKETS {
        1 => 0,
        2 => (rank != 0) as usize,
        _ => if rank == 0 { file >> 1 } else { (rank + 1).min(3) },
    };
    set * 2 + flip
}

/// Input index. Perspective 1 (black) sees the board upside down with colors swapped
#[inline(always)]
fn feature(v: usize, c: usize, pt: usize, sq: usize, view: usize) -> usize {
    (view >> 1) * 768 + ((c ^ v) * 6 + pt - 1) * 64 + (sq ^ (v * 56) ^ ((view & 1) * 7))
}

/// Hidden-layer values for one position, and the input changes from the previous position
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Acc {
    v: [[i16; H]; 2],
    ready: bool,
    len: u8,
    /// Perspective computed from scratch when the move was recorded (its king changed its view of the board), or 2
    fresh: u8,
    /// Changed input indices + 1 (negative for removed inputs), per perspective
    changes: [[i16; MAX_CHANGES]; 2],
}

/// The hidden layer of one perspective for the last board computed with one view, kept so that the next computation
/// with the same view only applies the squares that differ
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Cached {
    acc: [i16; H],
    board: [u8; 64],
}
/// Views per perspective (sets of input weights, each plain or mirrored)
const VIEWS: usize = KING_BUCKETS * 2;

/// Accs stacked along the sequence of positions
pub struct Accumulators {
    a: Box<[Acc]>,
    n: usize,
    /// [perspective * VIEWS + view]; empty when a king move never changes the view
    cache: Box<[Cached]>,
}

impl Accumulators {
    pub fn empty() -> Accumulators {
        init();
        // SAFETY: all zeros is a valid Acc; `reset` computes the first entry before anything is read
        let mut cache: Box<[Cached]> = unsafe { Box::new_zeroed_slice(if KING_VIEWS { 2 * VIEWS } else { 0 }).assume_init() };
        // An empty board has the biases as its hidden layer (they follow the weights of the last input, in the same form)
        let bias = weights(FEATURES - 1).wrapping_add(H);
        for e in cache.iter_mut() {
            // SAFETY: the biases are H values
            e.acc = unsafe { *(bias as *const [i16; H]) };
        }
        Accumulators { a: unsafe { Box::new_zeroed_slice(MAX_PLY + 2).assume_init() }, n: 1, cache }
    }

    /// Without storage, for a position that is about to be replaced
    pub fn released() -> Accumulators {
        Accumulators { a: Box::new([]), n: 1, cache: Box::new([]) }
    }

    /// Computes the hidden layer of the position from scratch
    pub fn reset(&mut self, board: &Tbl<u8, 64>) {
        self.n = 1;
        let a = &mut self.a[0];
        a.ready = true;
        for v in 0..2 {
            full_refresh(board, v, &mut a.v[v]);
        }
    }

    /// Keep only the current position (after a game move; no going back)
    pub fn keep_last(&mut self) {
        self.update();
        self.a[0] = self.a[self.n - 1];
        self.n = 1;
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        self.n -= 1;
    }

    /// Record a position with the same pieces (after a null move)
    #[inline(always)]
    pub fn push_same(&mut self) {
        debug_assert!(self.n < self.a.len());
        // SAFETY: the search never goes deeper than the stack
        let a = unsafe { self.a.get_unchecked_mut(self.n) };
        a.ready = false;
        a.len = 0;
        a.fresh = 2;
        self.n += 1;
    }

    /// Record the inputs changed by move m, from the board and the king squares before m is played
    #[inline]
    pub fn push(&mut self, m: Move, board: &Tbl<u8, 64>, us: usize, kings: [usize; 2]) {
        debug_assert!(self.n < self.a.len());
        // SAFETY: the search never goes deeper than the stack
        let a = unsafe { self.a.get_unchecked_mut(self.n) };
        a.ready = false;
        a.fresh = 2;
        let flip = [view(kings[0], 0), view(kings[1], 1)];
        let mut len = 0;
        let mut put = |c: usize, pt: usize, sq: usize, sign: i16| {
            for v in 0..2 {
                a.changes[v][len] = sign * (feature(v, c, pt, sq, flip[v]) as i16 + 1);
            }
            len += 1;
        };
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let pt = type_of(board[from]);
        put(us, pt, from, -1);
        if kind == EN_PASSANT {
            put(us ^ 1, PAWN, to ^ 8, -1);
        } else if board[to] != 0 {
            put(us ^ 1, type_of(board[to]), to, -1);
        }
        put(us, if kind == PROMOTION { m.promoted() } else { pt }, to, 1);
        if kind == CASTLING {
            let (rook_from, rook_to) = if to > from { (to + 1, to - 1) } else { (to - 2, to + 1) };
            put(us, ROOK, rook_from, -1);
            put(us, ROOK, rook_to, 1);
        }
        a.len = len as u8;
        if KING_VIEWS && pt == KING && view(from, us) != view(to, us) {
            refresh_moved(&mut self.cache, a, m, board, us);
        }
        self.n += 1;
    }

    /// Apply the recorded changes in order, starting from an already computed position
    fn update(&mut self) {
        let n = self.n;
        let mut i = n - 1;
        while !self.a[i].ready {
            i -= 1;
        }
        for j in i + 1..n {
            let (done, rest) = self.a.split_at_mut(j);
            let (prev, a) = (&done[j - 1], &mut rest[0]);
            for v in 0..2 {
                if KING_VIEWS && a.fresh as usize == v {
                    continue;
                }
                let mut sub = [core::ptr::null::<i16>(); MAX_CHANGES];
                let mut add = [core::ptr::null::<i16>(); MAX_CHANGES];
                let (mut ns, mut na) = (0, 0);
                for &c in &a.changes[v][..a.len as usize] {
                    let w = weights(c.unsigned_abs() as usize - 1);
                    if c < 0 {
                        sub[ns] = w;
                        ns += 1;
                    } else {
                        add[na] = w;
                        na += 1;
                    }
                }
                simd::apply(&prev.v[v], &mut a.v[v], &sub[..ns], &add[..na]);
            }
            a.ready = true;
        }
    }
}

#[inline(never)]
fn add_weights(acc: &mut [i16; H], f: usize) {
    let w = weights(f);
    if PACKED {
        let (a, w) = (acc.as_mut_ptr() as *mut u64, w as *const u64);
        for k in 0..H / 4 {
            // SAFETY: k < H / 4
            unsafe { a.add(k).write_unaligned(a.add(k).read_unaligned().wrapping_add(w.add(k).read_unaligned())) };
        }
    } else {
        for i in 0..H {
            // SAFETY: i < H
            acc[i] = acc[i].wrapping_add(unsafe { *w.add(i) });
        }
    }
}

#[inline(never)]
fn sub_weights(acc: &mut [i16; H], f: usize) {
    let w = weights(f);
    if PACKED {
        let (a, w) = (acc.as_mut_ptr() as *mut u64, w as *const u64);
        for k in 0..H / 4 {
            // SAFETY: k < H / 4
            unsafe { a.add(k).write_unaligned(a.add(k).read_unaligned().wrapping_sub(w.add(k).read_unaligned())) };
        }
    } else {
        for i in 0..H {
            // SAFETY: i < H
            acc[i] = acc[i].wrapping_sub(unsafe { *w.add(i) });
        }
    }
}

/// The hidden layer of perspective `v` (whose king is on `king`), from the cached board of the same view
#[inline(never)]
fn cached_refresh(cache: &mut [Cached], board: &Tbl<u8, 64>, v: usize, king: usize, out: &mut [i16; H]) {
    let view = view(king, v);
    let e = &mut cache[v * VIEWS + view];
    for row in 0..8 {
        let at = |b: &[u8; 64]| u64::from_le_bytes([b[row * 8], b[row * 8 + 1], b[row * 8 + 2], b[row * 8 + 3], b[row * 8 + 4], b[row * 8 + 5], b[row * 8 + 6], b[row * 8 + 7]]);
        if at(&e.board) == at(&board.0) {
            continue;
        }
        for sq in row * 8..row * 8 + 8 {
            let (old, new) = (e.board[sq], board[sq]);
            if old != new {
                if old != 0 {
                    sub_weights(&mut e.acc, feature(v, color_of(old), type_of(old), sq, view));
                }
                if new != 0 {
                    add_weights(&mut e.acc, feature(v, color_of(new), type_of(new), sq, view));
                }
                e.board[sq] = new;
            }
        }
    }
    *out = e.acc;
}

/// The mover's king changed its view of the board: its perspective is computed from scratch on the board after the move
#[inline(never)]
fn refresh_moved(cache: &mut [Cached], a: &mut Acc, m: Move, board: &Tbl<u8, 64>, us: usize) {
    let (from, to) = (m.from(), m.to());
    let mut b = Tbl(board.0);
    b[to] = b[from];
    b[from] = 0;
    if m.kind() == CASTLING {
        let (rook_from, rook_to) = if to > from { (to + 1, to - 1) } else { (to - 2, to + 1) };
        b[rook_to] = b[rook_from];
        b[rook_from] = 0;
    }
    cached_refresh(cache, &b, us, to, &mut a.v[us]);
    a.fresh = us as u8;
}

#[inline(never)]
fn full_refresh(board: &Tbl<u8, 64>, v: usize, acc: &mut [i16; H]) {
    let king = if KING_VIEWS { (0..64).find(|&sq| board[sq] == make_piece(v, KING)).unwrap_or(0) } else { 0 };
    let flip = view(king, v);
    // The biases follow the weights of the last input, in the same form
    let bias = weights(FEATURES - 1).wrapping_add(H);
    for i in 0..H {
        // SAFETY: i < H, and the biases are H values
        acc[i] = unsafe { *bias.add(i) };
    }
    for sq in 0..64 {
        let pc = board[sq];
        if pc != 0 {
            add_weights(acc, feature(v, color_of(pc), type_of(pc), sq, flip));
        }
    }
}

/// Evaluation from the side to move's view
pub fn evaluate(pos: &mut Pos) -> i32 {
    pos.nnue.update();
    let acc = &pos.nnue.a[pos.nnue.n - 1];
    #[cfg(debug_assertions)]
    {
        let mut fresh = [0i16; H];
        for v in 0..2 {
            full_refresh(&pos.board, v, &mut fresh);
            assert!(fresh == acc.v[v], "incremental hidden-layer update mismatch");
        }
    }
    let bucket = ((pos.occupied().count_ones() as usize).saturating_sub(2) / 4).min(BUCKETS - 1);
    // SAFETY: bucket < BUCKETS
    let w = unsafe { (core::ptr::addr_of!(NET.0) as *const i16).byte_add(OUT_W_OFFSET).add(bucket * 2 * H) };
    let out_b = unsafe { *(core::ptr::addr_of!(OUT_B) as *const i32).add(bucket) };
    // The squared activations are summed at full precision: 2^ACT_SHIFT times the unit of the output bias
    let x = (simd::output(&acc.v[pos.side], &acc.v[pos.side ^ 1], w) + ((out_b as i64) << ACT_SHIFT)) * (CP_SCALE * pawn_unit(pos) as i64);
    // Division rounding toward zero (shifts, since 64-bit division is expensive in WASM)
    const SHIFT: u32 = OUTPUT_SHIFT + ACT_SHIFT;
    let v = ((x + ((x >> 63) & ((1 << SHIFT) - 1))) >> SHIFT) as i32;
    // Damp the evaluation linearly while no pawn moves and nothing is captured, so that making progress scores higher than shuffling
    v - v * pos.state().rule50 as i32 / 189
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use super::*;
    use core::arch::wasm32::*;
    const LANES: usize = H / 8;
    /// Process the hidden layer 8 at a time. Written with explicit indices because the loop would not be unrolled
    macro_rules! unrolled {
        ($f:expr) => {{
            #[allow(unused_mut)]
            let mut f = $f;
            unrolled!(@ f; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
        }};
        (@ $f:ident; $($j:literal)*) => { $( if $j < LANES { $f($j); } )* };
    }
    #[inline(always)]
    unsafe fn load(p: *const i16, j: usize) -> v128 {
        v128_load(p.add(j * 8) as *const v128)
    }
    /// One expression per group for each shape a move can have (quiet or promotion; capture; castling; null move),
    /// so that no intermediate value is kept in a local
    #[inline(never)]
    pub fn apply(prev: &[i16; H], out: &mut [i16; H], sub: &[*const i16], add: &[*const i16]) {
        let (p, o) = (prev.as_ptr(), out.as_mut_ptr());
        // SAFETY: every pointer covers H values
        unsafe {
            match (sub, add) {
                (&[s0], &[a0]) => {
                    unrolled!(|j: usize| store(o, j, i64x2_add(i64x2_sub(load(p, j), load(s0, j)), load(a0, j))));
                }
                (&[s0, s1], &[a0]) => {
                    unrolled!(|j: usize| store(o, j, i64x2_add(i64x2_sub(i64x2_sub(load(p, j), load(s0, j)), load(s1, j)), load(a0, j))));
                }
                (&[s0, s1], &[a0, a1]) => {
                    // Rare shapes use a plain loop, which is smaller
                    for j in 0..LANES {
                        store(o, j, i64x2_add(i64x2_add(i64x2_sub(i64x2_sub(load(p, j), load(s0, j)), load(s1, j)), load(a0, j)), load(a1, j)));
                    }
                }
                _ => {
                    debug_assert!(sub.is_empty() && add.is_empty());
                    for j in 0..LANES {
                        store(o, j, load(p, j));
                    }
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i16, j: usize, x: v128) {
        v128_store(p.add(j * 8) as *mut v128, x)
    }
    // v128.const is rebuilt inside the loop and is expensive, so load it from memory once
    static K: [v128; 3] = [i16x8(QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16), i32x4(0, 0, 0, 0), i16x8(-32768, -32768, -32768, -32768, -32768, -32768, -32768, -32768)];
    /// Sum clamp(x, 0, QA)^2 w. The products are widened to 64 bits, which is the cheapest multiply-and-add here
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i16) -> i64 {
        // SAFETY: K has three entries; w covers 2 * H values
        let [qa, zero, top] = unsafe { [0, 1, 2].map(|i| core::ptr::read_volatile(&K[i])) };
        let (mut s0, mut s1, mut s2, mut s3) = (zero, zero, zero, zero);
        macro_rules! acc8 {
            ($x:expr, $w:expr) => {{
                let (x, w): (v128, *const i16) = ($x, $w);
                let x = v128_xor(x, top);
                let x = i16x8_min(v128_and(i16x8_ge(x, zero), x), qa);
                // `zero` is read from memory, so the compiler cannot tell that the squares are not negative;
                // otherwise it splits the signed widening multiplies below into three instructions each
                let y = v128_or(x, zero);
                let (lo, hi) = (i32x4_extmul_low_i16x8(x, y), i32x4_extmul_high_i16x8(x, y));
                // The weights are widened as they are loaded, which costs the same as a plain load
                let (w0, w1) = (i32x4_load_extend_i16x4(w), i32x4_load_extend_i16x4(w.add(4)));
                s0 = i64x2_add(s0, i64x2_extmul_low_i32x4(lo, w0));
                s1 = i64x2_add(s1, i64x2_extmul_high_i32x4(lo, w0));
                s2 = i64x2_add(s2, i64x2_extmul_low_i32x4(hi, w1));
                s3 = i64x2_add(s3, i64x2_extmul_high_i32x4(hi, w1));
            }};
        }
        unrolled!(|j: usize| unsafe {
            acc8!(load(us.as_ptr(), j), w.add(j * 8));
            acc8!(load(them.as_ptr(), j), w.add(H + j * 8));
        });
        let t = i64x2_add(i64x2_add(s0, s1), i64x2_add(s2, s3));
        i64x2_extract_lane::<0>(t) + i64x2_extract_lane::<1>(t)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod simd {
    use super::*;
    pub fn apply(prev: &[i16; H], out: &mut [i16; H], sub: &[*const i16], add: &[*const i16]) {
        for i in 0..H {
            let mut x = prev[i];
            // SAFETY: every pointer covers H values
            for &w in sub {
                x = x.wrapping_sub(unsafe { *w.add(i) });
            }
            for &w in add {
                x = x.wrapping_add(unsafe { *w.add(i) });
            }
            out[i] = x;
        }
    }
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i16) -> i64 {
        let mut sum = 0;
        for (k, a) in [us, them].into_iter().enumerate() {
            for i in 0..H {
                let x = (a[i] as i64).clamp(0, QA as i64);
                // SAFETY: w covers 2 * H values
                sum += x * x * unsafe { *w.add(k * H + i) } as i64;
            }
        }
        sum
    }
}
