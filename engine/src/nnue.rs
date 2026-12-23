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
const FEATURES: usize = 2 * 6 * 64;
/// Maximum number of inputs changed by one move (castling: king and rook, each off and on)
const MAX_CHANGES: usize = 4;
const BUCKETS: usize = 8;
const QA: i32 = 1024;
const OUTPUT_SHIFT: u32 = 22;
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
/// (64-bit addition is correct up to carries between lanes, and cheaper than adding eight i16).
/// Lane i is recovered by adding the sign bit of the lane below it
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
        }
        let i16_at = |o: usize| i16::from_le_bytes([buf[o], buf[o + 1]]);
        let out_w = &mut *core::ptr::addr_of_mut!(OUT_W.0);
        for (i, w) in out_w.iter_mut().enumerate() {
            *w = i16_at(OUT_W_OFFSET + 2 * i) as i32;
        }
        let out_b = &mut (*core::ptr::addr_of_mut!(OUT_B)).0;
        for i in 0..BUCKETS {
            let o = OUT_B_OFFSET + 4 * i;
            out_b[i] = i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        }
    });
}
/// Output weights widened to i32, and the output biases. Filled in by init
static mut OUT_W: Aligned<[i32; BUCKETS * 2 * H]> = Aligned([0; BUCKETS * 2 * H]);
static mut OUT_B: Tbl<i32, BUCKETS> = Tbl([0; BUCKETS]);

#[inline(always)]
fn weights(f: usize) -> *const i16 {
    debug_assert!(f < FEATURES);
    // SAFETY: f < FEATURES
    unsafe { (core::ptr::addr_of!(NET.0) as *const u8).add(W_OFFSET + f * H * 2) as *const i16 }
}

/// Input index. Perspective 1 (black) sees the board upside down with colors swapped
#[inline(always)]
fn feature(v: usize, c: usize, pt: usize, sq: usize) -> usize {
    ((c ^ v) * 6 + pt - 1) * 64 + (sq ^ (v * 56))
}

/// Hidden-layer values for one position, and the input changes from the previous position
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Acc {
    v: [[i16; H]; 2],
    ready: bool,
    len: u8,
    /// Changed input indices + 1 (negative for removed inputs), per perspective
    changes: [[i16; MAX_CHANGES]; 2],
}

/// Accs stacked along the sequence of positions
pub struct Accumulators {
    a: Box<[Acc]>,
    n: usize,
}

impl Accumulators {
    pub fn empty() -> Accumulators {
        init();
        Accumulators { a: vec![Acc { v: [[0; H]; 2], ready: true, len: 0, changes: [[0; MAX_CHANGES]; 2] }; MAX_PLY + 10].into_boxed_slice(), n: 1 }
    }

    /// Without storage, for a position that is about to be replaced
    pub fn released() -> Accumulators {
        Accumulators { a: Box::new([]), n: 1 }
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
        self.n += 1;
    }

    /// Record the inputs changed by move m, from the board before m is played
    #[inline]
    pub fn push(&mut self, m: Move, board: &Tbl<u8, 64>, us: usize) {
        debug_assert!(self.n < self.a.len());
        // SAFETY: the search never goes deeper than the stack
        let a = unsafe { self.a.get_unchecked_mut(self.n) };
        a.ready = false;
        let mut len = 0;
        let mut put = |c: usize, pt: usize, sq: usize, sign: i16| {
            for v in 0..2 {
                a.changes[v][len] = sign * (feature(v, c, pt, sq) as i16 + 1);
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

fn full_refresh(board: &Tbl<u8, 64>, v: usize, acc: &mut [i16; H]) {
    // The biases follow the weights of the last input, in the same form
    let bias = weights(FEATURES - 1).wrapping_add(H);
    for i in 0..H {
        // SAFETY: i < H, and the biases are H values
        acc[i] = unsafe { *bias.add(i) };
    }
    for sq in 0..64 {
        let pc = board[sq];
        if pc != 0 {
            add_weights(acc, feature(v, color_of(pc), type_of(pc), sq));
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
    let w = unsafe { (core::ptr::addr_of!(OUT_W.0) as *const i32).add(bucket * 2 * H) };
    let out_b = unsafe { *(core::ptr::addr_of!(OUT_B) as *const i32).add(bucket) };
    let x = (simd::output(&acc.v[pos.side], &acc.v[pos.side ^ 1], w) as i64 + out_b as i64) * (CP_SCALE * pawn_unit(pos) as i64);
    // Division rounding toward zero (shifts, since 64-bit division is expensive in WASM)
    ((x + ((x >> 63) & ((1 << OUTPUT_SHIFT) - 1))) >> OUTPUT_SHIFT) as i32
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
    pub fn apply(prev: &[i16; H], out: &mut [i16; H], sub: &[*const i16], add: &[*const i16]) {
        let mut x = [i16x8_splat(0); LANES];
        // SAFETY: every pointer covers H values
        unsafe {
            unrolled!(|j: usize| x[j] = load(prev.as_ptr(), j));
            for &w in sub {
                unrolled!(|j: usize| x[j] = i64x2_sub(x[j], load(w, j)));
            }
            for &w in add {
                unrolled!(|j: usize| x[j] = i64x2_add(x[j], load(w, j)));
            }
            unrolled!(|j: usize| v128_store(out.as_mut_ptr().add(j * 8) as *mut v128, x[j]));
        }
    }
    // v128.const is rebuilt inside the loop and is expensive, so load it from memory once
    static K: [v128; 4] = [i16x8(QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16, QA as i16), i32x4(64, 64, 64, 64), i32x4(0, 0, 0, 0), i16x8(0, 1, 1, 1, 0, 1, 1, 1)];
    /// Sum a(x) w, a(x) = (clamp(x, 0, QA)^2 + 64) >> 7
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i32) -> i32 {
        // SAFETY: K has four entries; w covers 2 * H values
        let [qa, round, zero, carry] = unsafe { [0, 1, 2, 3].map(|i| core::ptr::read_volatile(&K[i])) };
        let mut s = [zero; 4];
        let mut acc8 = |s0: usize, x: v128, w: *const i32| unsafe {
            let x = i16x8_add(x, v128_and(i64x2_shl(x, 1), carry));
            let x = i16x8_min(v128_and(i16x8_ge(x, zero), x), qa);
            let lo = i32x4_shr(i32x4_add(i32x4_extmul_low_i16x8(x, x), round), 7);
            let hi = i32x4_shr(i32x4_add(i32x4_extmul_high_i16x8(x, x), round), 7);
            s[s0] = i32x4_add(s[s0], i32x4_mul(lo, v128_load(w as *const v128)));
            s[s0 + 1] = i32x4_add(s[s0 + 1], i32x4_mul(hi, v128_load(w.add(4) as *const v128)));
        };
        unrolled!(|j: usize| unsafe {
            acc8(0, load(us.as_ptr(), j), w.add(j * 8));
            acc8(2, load(them.as_ptr(), j), w.add(H + j * 8));
        });
        let t = i32x4_add(i32x4_add(s[0], s[1]), i32x4_add(s[2], s[3]));
        i32x4_extract_lane::<0>(t) + i32x4_extract_lane::<1>(t) + i32x4_extract_lane::<2>(t) + i32x4_extract_lane::<3>(t)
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
    pub fn output(us: &[i16; H], them: &[i16; H], w: *const i32) -> i32 {
        let mut sum = 0;
        for (k, a) in [us, them].into_iter().enumerate() {
            for i in 0..H {
                let x = (a[i] as i32).clamp(0, QA) << 4;
                // SAFETY: w covers 2 * H values
                sum += ((x * x + (1 << 14)) >> 15) * unsafe { *w.add(k * H + i) };
            }
        }
        sum
    }
}
