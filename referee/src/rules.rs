// SPDX-License-Identifier: MIT
// See referee/LICENSE-MIT.
//! Rules of chess for the referee and for checking the engine's move generation (based on tinyai.run's chess starter (MIT)).
//! Sections 1 and 2 are the starter's board and legal moves. Section 3 adds what a referee needs to end a game.
#![allow(dead_code)]

// ---- 1. The board --------------------------------------------------------------------------------------------
// Square = file + 8 * rank, counted from 0: a1 = 0, h1 = 7, a8 = 56. White pieces are positive numbers, black negative.

pub const P: i8 = 1;
pub const N: i8 = 2;
pub const B: i8 = 3;
pub const R: i8 = 4;
pub const Q: i8 = 5;
pub const K: i8 = 6;

#[derive(Clone, Copy, PartialEq)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    /// 0, or the piece a pawn becomes (N, B, R, Q)
    pub promo: i8,
}

impl Move {
    /// The move in UCI notation, such as e2e4 or e7e8q
    pub fn uci(&self) -> String {
        let name = |sq: u8| format!("{}{}", (b'a' + sq % 8) as char, sq / 8 + 1);
        format!("{}{}{}", name(self.from), name(self.to), ["", "", "n", "b", "r", "q"][self.promo as usize])
    }
}

#[derive(Clone, PartialEq)]
pub struct Pos {
    pub b: [i8; 64],
    pub white: bool,
    /// bit 0: white O-O, 1: white O-O-O, 2: black O-O, 3: black O-O-O
    pub castle: u8,
    /// The square a pawn passed over in the last move (en passant)
    pub ep: Option<u8>,
}

impl Pos {
    pub fn start() -> Pos {
        Pos::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    pub fn from_fen(fen: &str) -> Option<Pos> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 3 {
            return None;
        }
        let mut b = [0i8; 64];
        let mut rank = 7;
        let mut file = 0;
        for c in fields[0].chars() {
            if c == '/' {
                rank -= 1;
                file = 0;
            } else if let Some(empty) = c.to_digit(10) {
                file += empty as i32;
            } else {
                let piece = match c.to_ascii_lowercase() { 'p' => P, 'n' => N, 'b' => B, 'r' => R, 'q' => Q, 'k' => K, _ => return None };
                if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                    return None;
                }
                b[(rank * 8 + file) as usize] = if c.is_ascii_uppercase() { piece } else { -piece };
                file += 1;
            }
        }
        let mut castle = 0;
        for c in fields[2].chars() {
            castle |= match c { 'K' => 1, 'Q' => 2, 'k' => 4, 'q' => 8, _ => 0 };
        }
        // the en passant square, such as e3
        let ep = match fields.get(3).map(|s| s.as_bytes()) {
            Some(&[file @ b'a'..=b'h', rank @ b'1'..=b'8']) => Some(file - b'a' + 8 * (rank - b'1')),
            _ => None,
        };
        Some(Pos { b, white: fields[1] == "w", castle, ep })
    }

    /// The piece on file f, rank r (0 for empty), or None off the board
    pub fn at(&self, f: i32, r: i32) -> Option<i8> {
        if (0..8).contains(&f) && (0..8).contains(&r) { Some(self.b[(r * 8 + f) as usize]) } else { None }
    }

    /// The position after `m` (the move is assumed to follow how the pieces move)
    pub fn make(&self, m: Move) -> Pos {
        let mut n = self.clone();
        let (from, to) = (m.from as usize, m.to as usize);
        let piece = n.b[from];
        let pawn = piece.abs() == P;
        if pawn && n.b[to] == 0 && from % 8 != to % 8 {
            n.b[(to as i32 - 8 * piece.signum() as i32) as usize] = 0; // en passant takes the pawn behind
        }
        n.ep = if pawn && from.abs_diff(to) == 16 { Some(((from + to) / 2) as u8) } else { None };
        if piece.abs() == K && from.abs_diff(to) == 2 {
            // castling: the rook jumps over the king
            let (rook_from, rook_to) = if to > from { (from + 3, from + 1) } else { (from - 4, from - 1) };
            n.b[rook_to] = n.b[rook_from];
            n.b[rook_from] = 0;
        }
        n.b[to] = if m.promo != 0 { piece.signum() * m.promo } else { piece };
        n.b[from] = 0;
        // a king or rook that moves (or a rook that is taken) loses its castling rights
        for sq in [from, to] {
            n.castle &= match sq {
                0 => !2,
                7 => !1,
                4 => !3,
                56 => !8,
                63 => !4,
                60 => !12,
                _ => !0,
            };
        }
        n.white = !self.white;
        n
    }
}

// ---- 2. Legal moves ------------------------------------------------------------------------------------------
// `pseudo_moves` lists the moves the pieces can make; `legal` drops those that leave the own king in check.

pub const KNIGHT: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
pub const KING: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
pub const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
pub const ORTHO: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Adds a move; a pawn reaching the last rank adds one move for each piece it can become
pub fn push_move(out: &mut Vec<Move>, from: usize, to: usize, promotes: bool) {
    let (from, to) = (from as u8, to as u8);
    if promotes {
        for promo in [Q, R, B, N] {
            out.push(Move { from, to, promo });
        }
    } else {
        out.push(Move { from, to, promo: 0 });
    }
}

impl Pos {
    /// Is `sq` attacked by white (`by_white`) or black?
    pub fn attacked(&self, sq: usize, by_white: bool) -> bool {
        let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
        let s: i8 = if by_white { 1 } else { -1 };
        if self.at(f - 1, r - s as i32) == Some(s * P) || self.at(f + 1, r - s as i32) == Some(s * P) {
            return true;
        }
        if KNIGHT.iter().any(|&(df, dr)| self.at(f + df, r + dr) == Some(s * N)) || KING.iter().any(|&(df, dr)| self.at(f + df, r + dr) == Some(s * K)) {
            return true;
        }
        // sliding pieces: walk each line until the first piece
        for (dirs, slider) in [(DIAG, B), (ORTHO, R)] {
            for (df, dr) in dirs {
                let (mut x, mut y) = (f + df, r + dr);
                while let Some(p) = self.at(x, y) {
                    if p != 0 {
                        if p == s * slider || p == s * Q {
                            return true;
                        }
                        break;
                    }
                    x += df;
                    y += dr;
                }
            }
        }
        false
    }

    pub fn king_square(&self, white: bool) -> usize {
        let king = if white { K } else { -K };
        self.b.iter().position(|&p| p == king).unwrap_or(0)
    }

    pub fn in_check(&self) -> bool {
        self.attacked(self.king_square(self.white), !self.white)
    }

    pub fn pseudo_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(48);
        let me: i8 = if self.white { 1 } else { -1 };
        for from in 0..64 {
            let piece = self.b[from];
            if piece * me <= 0 {
                continue;
            }
            let (f, r) = ((from % 8) as i32, (from / 8) as i32);
            match piece.abs() {
                P => {
                    let last = if self.white { 7 } else { 0 };
                    let start = if self.white { 1 } else { 6 };
                    let ahead = r + me as i32;
                    if self.at(f, ahead) == Some(0) {
                        push_move(&mut out, from, (ahead * 8 + f) as usize, ahead == last);
                        if r == start && self.at(f, ahead + me as i32) == Some(0) {
                            push_move(&mut out, from, ((ahead + me as i32) * 8 + f) as usize, false);
                        }
                    }
                    for df in [-1, 1] {
                        let to = (ahead * 8 + f + df) as usize;
                        match self.at(f + df, ahead) {
                            Some(t) if t * me < 0 => push_move(&mut out, from, to, ahead == last),
                            Some(0) if self.ep == Some(to as u8) => push_move(&mut out, from, to, false),
                            _ => {}
                        }
                    }
                }
                N | K => {
                    let jumps = if piece.abs() == N { KNIGHT } else { KING };
                    for (df, dr) in jumps {
                        if let Some(t) = self.at(f + df, r + dr) {
                            if t * me <= 0 {
                                push_move(&mut out, from, ((r + dr) * 8 + f + df) as usize, false);
                            }
                        }
                    }
                    if piece.abs() == K {
                        self.castling_moves(from, &mut out);
                    }
                }
                kind => {
                    let dirs: &[(i32, i32)] = match kind {
                        B => &DIAG,
                        R => &ORTHO,
                        _ => &KING, // the queen: all eight directions
                    };
                    for &(df, dr) in dirs {
                        let (mut x, mut y) = (f + df, r + dr);
                        while let Some(t) = self.at(x, y) {
                            if t * me <= 0 {
                                push_move(&mut out, from, (y * 8 + x) as usize, false);
                            }
                            if t != 0 {
                                break;
                            }
                            x += df;
                            y += dr;
                        }
                    }
                }
            }
        }
        out
    }

    /// Castling needs the right, empty squares between king and rook, and no attacked square on the king's way
    pub fn castling_moves(&self, from: usize, out: &mut Vec<Move>) {
        let base = if self.white { 0 } else { 56 };
        let rights = if self.white { self.castle & 3 } else { (self.castle >> 2) & 3 };
        let rook = if self.white { R } else { -R };
        let them = !self.white;
        if from != base + 4 || rights == 0 || self.attacked(base + 4, them) {
            return;
        }
        let empty = |s: usize| self.b[base + s] == 0;
        let safe = |s: usize| !self.attacked(base + s, them);
        if rights & 1 != 0 && self.b[base + 7] == rook && empty(5) && empty(6) && safe(5) && safe(6) {
            out.push(Move { from: from as u8, to: (base + 6) as u8, promo: 0 });
        }
        if rights & 2 != 0 && self.b[base] == rook && empty(1) && empty(2) && empty(3) && safe(2) && safe(3) {
            out.push(Move { from: from as u8, to: (base + 2) as u8, promo: 0 });
        }
    }

    /// Legal moves, each with the position it leads to
    pub fn legal(&self) -> Vec<(Move, Pos)> {
        let mut out = Vec::new();
        for m in self.pseudo_moves() {
            let next = self.make(m);
            if !next.attacked(next.king_square(self.white), next.white) {
                out.push((m, next));
            }
        }
        out
    }

    pub fn is_capture(&self, m: Move) -> bool {
        self.b[m.to as usize] != 0 || (self.b[m.from as usize].abs() == P && m.from % 8 != m.to % 8)
    }
}

// ---- 3. Ending a game ----------------------------------------------------------------------------------------

/// What identifies a position for the repetition rule: the board, the side to move, the castling rights and
/// the en passant square (only when a pawn can really take there)
pub type RepKey = ([i8; 64], bool, u8, Option<u8>);

impl Pos {
    /// Parses a move in UCI notation. None if it is not legal here
    pub fn parse_uci(&self, s: &str) -> Option<(Move, Pos)> {
        self.legal().into_iter().find(|(m, _)| m.uci() == s)
    }

    pub fn rep_key(&self) -> RepKey {
        let takes_ep = |m: &Move| Some(m.to) == self.ep && self.b[m.from as usize].abs() == P;
        let ep = if self.ep.is_some() && self.legal().iter().any(|(m, _)| takes_ep(m)) { self.ep } else { None };
        (self.b, self.white, self.castle, ep)
    }

    /// Neither side can mate by any sequence of legal moves: king against king, with one knight, or with any number of
    /// bishops that all stand on squares of one color
    pub fn insufficient_material(&self) -> bool {
        let (mut knights, mut light, mut dark) = (0, 0, 0);
        for sq in 0..64 {
            match self.b[sq].abs() {
                0 | K => {}
                N => knights += 1,
                B if (sq % 8 + sq / 8) % 2 == 1 => light += 1,
                B => dark += 1,
                _ => return false,
            }
        }
        if knights == 0 { light == 0 || dark == 0 } else { knights == 1 && light + dark == 0 }
    }

    /// Does `m` reset the 50-move counter (a pawn move or a capture)?
    pub fn is_irreversible(&self, m: Move) -> bool {
        self.b[m.from as usize].abs() == P || self.b[m.to as usize] != 0
    }

    /// Number of leaf positions `depth` plies ahead
    pub fn perft(&self, depth: u32) -> u64 {
        let moves = self.legal();
        if depth <= 1 {
            return if depth == 0 { 1 } else { moves.len() as u64 };
        }
        moves.iter().map(|(_, next)| next.perft(depth - 1)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_known_values() {
        assert_eq!(Pos::start().perft(4), 197_281);
        let kiwipete = Pos::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(kiwipete.perft(3), 97_862);
        let endgame = Pos::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(endgame.perft(4), 43_238);
        let promotions = Pos::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1").unwrap();
        assert_eq!(promotions.perft(3), 9_467);
        let middle = Pos::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(middle.perft(3), 62_379);
    }

    #[test]
    fn insufficient() {
        let draw = |fen: &str| Pos::from_fen(fen).unwrap().insufficient_material();
        assert!(draw("8/8/4k3/8/8/3K4/8/8 w - - 0 1"));
        assert!(draw("8/8/4k3/8/8/3KN3/8/8 w - - 0 1"));
        assert!(draw("8/8/4kb2/8/8/3KB3/8/8 w - - 0 1")); // bishops on squares of one color
        assert!(!draw("8/8/4kb2/8/8/3K1B2/8/8 w - - 0 1")); // bishops on squares of both colors
        assert!(!draw("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3KP3/8/8 w - - 0 1"));
    }

    #[test]
    fn en_passant_counts_only_when_possible() {
        let after_e4 = Pos::start().parse_uci("e2e4").unwrap().1;
        assert_eq!(after_e4.ep, Some(20));
        assert_eq!(after_e4.rep_key().3, None);
    }
}
