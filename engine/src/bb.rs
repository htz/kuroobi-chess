//! Bitboards (a1 = bit 0, h1 = bit 7, a8 = bit 56) and attack tables
use crate::util::Tbl;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xFF;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline(always)]
pub fn bit(sq: usize) -> u64 {
    1u64 << sq
}
#[inline(always)]
pub fn lsb(b: u64) -> usize {
    debug_assert!(b != 0);
    b.trailing_zeros() as usize
}
/// Removes and returns the lowest square
#[inline(always)]
pub fn pop(b: &mut u64) -> usize {
    let s = lsb(*b);
    *b &= *b - 1;
    s
}
#[inline(always)]
pub fn more_than_one(b: u64) -> bool {
    b & b.wrapping_sub(1) != 0
}

/// The square (df, dr) away from `sq` as a bitboard, or 0 off the board
const fn step(sq: usize, df: i32, dr: i32) -> u64 {
    let f = (sq & 7) as i32 + df;
    let r = (sq >> 3) as i32 + dr;
    if f >= 0 && f < 8 && r >= 0 && r < 8 { 1u64 << (r * 8 + f) } else { 0 }
}

/// All squares from `sq` in direction (df, dr) up to the edge
const fn ray(sq: usize, df: i32, dr: i32) -> u64 {
    let mut b = 0;
    let mut k = 1;
    while k < 8 {
        b |= step(sq, df * k, dr * k);
        k += 1;
    }
    b
}

const fn steps(deltas: &[(i32, i32)]) -> Tbl<u64, 64> {
    let mut t = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut i = 0;
        while i < deltas.len() {
            t[sq] |= step(sq, deltas[i].0, deltas[i].1);
            i += 1;
        }
        sq += 1;
    }
    Tbl(t)
}

pub static KNIGHT_ATT: Tbl<u64, 64> = steps(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
pub static KING_ATT: Tbl<u64, 64> = steps(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
/// Squares a pawn of the color attacks: [color * 64 + square]
pub static PAWN_ATT: Tbl<u64, 128> = {
    let (w, b) = (steps(&[(-1, 1), (1, 1)]), steps(&[(-1, -1), (1, -1)]));
    let mut t = [0; 128];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = w.0[sq];
        t[64 + sq] = b.0[sq];
        sq += 1;
    }
    Tbl(t)
};

/// Index of a line through a square
pub const DIAG: usize = 0;
pub const ANTI: usize = 1;
pub const FILE: usize = 2;
pub const RANK: usize = 3;
/// Two squares that share no line
pub const NO_LINE: usize = 4;

/// The lines through a square, without the square itself: [square * 8 + line]. Entries 4..8 are empty
pub static LINES: Tbl<u64, 512> = {
    let mut t = [0; 512];
    let mut sq = 0;
    while sq < 64 {
        t[sq * 8 + DIAG] = ray(sq, 1, 1) | ray(sq, -1, -1);
        t[sq * 8 + ANTI] = ray(sq, -1, 1) | ray(sq, 1, -1);
        t[sq * 8 + FILE] = ray(sq, 0, 1) | ray(sq, 0, -1);
        t[sq * 8 + RANK] = ray(sq, 1, 0) | ray(sq, -1, 0);
        sq += 1;
    }
    Tbl(t)
};

/// Which line two squares share (NO_LINE if none): [a * 64 + b]
pub static ALIGN: Tbl<u8, 4096> = {
    let mut t = [NO_LINE as u8; 4096];
    let mut a = 0;
    while a < 64 {
        let mut line = 0;
        while line < 4 {
            let mut m = LINES.0[a * 8 + line];
            while m != 0 {
                t[a * 64 + m.trailing_zeros() as usize] = line as u8;
                m &= m - 1;
            }
            line += 1;
        }
        a += 1;
    }
    Tbl(t)
};

/// Attacks along a rank: [inner six occupancy bits * 8 + file] gives the attacked files
static RANK_ATT: Tbl<u8, 512> = {
    let mut t = [0; 512];
    let mut occ6 = 0;
    while occ6 < 64 {
        let occ = (occ6 << 1) as u8;
        let mut f = 0;
        while f < 8 {
            let mut a = 0u8;
            let mut x = f as i32 + 1;
            while x < 8 {
                a |= 1 << x;
                if occ & (1 << x) != 0 {
                    break;
                }
                x += 1;
            }
            x = f as i32 - 1;
            while x >= 0 {
                a |= 1 << x;
                if occ & (1 << x) != 0 {
                    break;
                }
                x -= 1;
            }
            t[occ6 * 8 + f] = a;
            f += 1;
        }
        occ6 += 1;
    }
    Tbl(t)
};

/// The line through `a` and `b` without `a`, or empty if they share none
#[inline(always)]
pub fn line(a: usize, b: usize) -> u64 {
    LINES[a * 8 + ALIGN[a * 64 + b] as usize]
}

/// Squares strictly between two squares on one line (empty if they share none)
#[inline(always)]
pub fn between(a: usize, b: usize) -> u64 {
    line(a, b) & ((!0u64 << a) ^ (!0u64 << b)) & !bit(b)
}

#[inline(always)]
fn rank_attacks(sq: usize, occ: u64) -> u64 {
    let shift = sq & 56;
    let occ6 = (occ >> (shift + 1)) as usize & 63;
    (RANK_ATT[occ6 * 8 + (sq & 7)] as u64) << shift
}

/// A diagonal has one square per file. A multiplication gathers its inner six occupancy bits, the rank table gives
/// the attacked files, and a second multiplication spreads them back over the diagonal
#[inline(always)]
fn diag_attacks(sq: usize, occ: u64, mask: u64) -> u64 {
    let occ6 = ((occ & mask).wrapping_mul(FILE_A << 1) >> 58) as usize;
    (RANK_ATT[occ6 * 8 + (sq & 7)] as u64).wrapping_mul(FILE_A) & mask
}

/// The same along a file, whose squares are gathered in reverse order (rank 7 first)
#[inline(always)]
fn file_attacks(sq: usize, occ: u64) -> u64 {
    let file = sq & 7;
    let occ6 = (((occ >> file) & FILE_A).wrapping_mul(0x0080_4020_1008_0400) >> 58) as usize;
    ((RANK_ATT[occ6 * 8 + (7 - (sq >> 3))] as u64).wrapping_mul(0x8040_2010_0804_0201) & FILE_H) >> (7 - file)
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    diag_attacks(sq, occ, LINES[sq * 8 + DIAG]) | diag_attacks(sq, occ, LINES[sq * 8 + ANTI])
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    file_attacks(sq, occ) | rank_attacks(sq, occ)
}

/// Squares a bishop attacks on an empty board
#[inline(always)]
pub fn bishop_lines(sq: usize) -> u64 {
    LINES[sq * 8 + DIAG] | LINES[sq * 8 + ANTI]
}
/// Squares a rook attacks on an empty board
#[inline(always)]
pub fn rook_lines(sq: usize) -> u64 {
    LINES[sq * 8 + FILE] | LINES[sq * 8 + RANK]
}

/// Keys for hashing positions
const fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
const fn keys<const N: usize>(seed: u64) -> Tbl<u64, N> {
    let mut t = [0; N];
    let mut s = seed;
    let mut i = 0;
    while i < N {
        t[i] = splitmix(&mut s);
        i += 1;
    }
    Tbl(t)
}
/// [piece * 64 + square]
pub static ZOB_PIECE: Tbl<u64, 1024> = keys(1);
/// [file of the en passant square]
pub static ZOB_EP: Tbl<u64, 8> = keys(2);
/// [castling rights]
pub static ZOB_CASTLE: Tbl<u64, 16> = keys(3);
pub const ZOB_SIDE: u64 = 0x9D39_247E_3377_6D41;
