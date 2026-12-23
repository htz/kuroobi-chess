//! Colors, pieces and moves
pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 1;
pub const KNIGHT: usize = 2;
pub const BISHOP: usize = 3;
pub const ROOK: usize = 4;
pub const QUEEN: usize = 5;
pub const KING: usize = 6;

/// A piece on the board: type | color << 3. 0 is an empty square
#[inline(always)]
pub fn make_piece(color: usize, pt: usize) -> u8 {
    (pt | color << 3) as u8
}
#[inline(always)]
pub fn type_of(pc: u8) -> usize {
    (pc & 7) as usize
}
#[inline(always)]
pub fn color_of(pc: u8) -> usize {
    (pc >> 3) as usize
}

/// No square (for the en passant square)
pub const NO_SQ: u8 = 64;

/// Castling rights
pub const WHITE_OO: u8 = 1;
pub const WHITE_OOO: u8 = 2;
pub const BLACK_OO: u8 = 4;
pub const BLACK_OOO: u8 = 8;

pub const NORMAL: u16 = 0;
pub const PROMOTION: u16 = 1 << 14;
pub const EN_PASSANT: u16 = 2 << 14;
pub const CASTLING: u16 = 3 << 14;

/// A move: to 6 bits, from 6 bits, promotion piece - KNIGHT 2 bits, kind 2 bits. Castling is the king's move (e1g1)
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize) -> Move {
        Move((to | from << 6) as u16)
    }
    #[inline(always)]
    pub fn with_kind(from: usize, to: usize, kind: u16) -> Move {
        Move((to | from << 6) as u16 | kind)
    }
    #[inline(always)]
    pub fn promotion(from: usize, to: usize, pt: usize) -> Move {
        Move((to | from << 6 | (pt - KNIGHT) << 12) as u16 | PROMOTION)
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline(always)]
    pub fn kind(self) -> u16 {
        self.0 & (3 << 14)
    }
    /// The piece a pawn becomes (valid for promotions only)
    #[inline(always)]
    pub fn promoted(self) -> usize {
        ((self.0 >> 12) & 3) as usize + KNIGHT
    }
    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
    /// UCI notation, such as e2e4 or e7e8q
    pub fn uci(self) -> String {
        let mut s = square_name(self.from());
        s.push_str(&square_name(self.to()));
        if self.kind() == PROMOTION {
            s.push(b"nbrq"[self.promoted() - KNIGHT] as char);
        }
        s
    }
}

pub fn square_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq & 7) as u8) as char, (b'1' + (sq >> 3) as u8) as char)
}
