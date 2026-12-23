//! Transposition table. Buckets of 3 entries. The low 32 hash bits select the bucket; the high 32 bits are matched
use crate::util::UVec;

pub const UPPER: u8 = 1;
pub const LOWER: u8 = 2;
pub const EXACT: u8 = 3;
/// Depth of records that hold only the static evaluation
pub const DEPTH_NONE: i32 = -2;

#[derive(Clone, Copy, Default)]
pub struct Entry {
    key: u32,
    pub mv: u16,
    pub value: i16,
    pub eval: i16,
    pub depth: i8,
    /// Bound 2 bits, PV 1 bit, generation 5 bits
    flags: u8,
}
impl Entry {
    #[inline(always)]
    pub fn bound(&self) -> u8 {
        self.flags & 3
    }
    #[inline(always)]
    pub fn is_pv(&self) -> bool {
        self.flags & 4 != 0
    }
    #[inline(always)]
    fn used(&self) -> bool {
        self.flags != 0
    }
    #[inline(always)]
    fn age(&self, generation: u8) -> i32 {
        (generation.wrapping_sub(self.flags >> 3) & 31) as i32
    }
}

const WAYS: usize = 3;
/// Memory is charged for, so the table is small: this many bytes
pub const TT_BYTES: usize = 64 * 1024;
const CLUSTERS: usize = TT_BYTES / (WAYS * core::mem::size_of::<Entry>());

pub struct TT {
    t: UVec<Entry>,
    generation: u8,
}

impl TT {
    pub fn new() -> TT {
        TT { t: UVec(vec![Entry::default(); CLUSTERS * WAYS]), generation: 0 }
    }
    pub fn new_search(&mut self) {
        self.generation = (self.generation + 1) & 31;
    }
    /// (slot, contents, same position). If the position is absent, the slot of the least valuable entry in the bucket
    #[inline(always)]
    pub fn probe(&self, key: u64) -> (usize, Entry, bool) {
        let key32 = (key >> 32) as u32;
        let base = ((key as u32 as u64 * CLUSTERS as u64) >> 32) as usize * WAYS;
        if let Some(i) = (base..base + WAYS).find(|&i| self.t[i].used() && self.t[i].key == key32) {
            return (i, self.t[i], true);
        }
        let worth = |e: &Entry| if e.used() { e.depth as i32 + 3 } else { 0 } - 8 * e.age(self.generation);
        let i = (base + 1..base + WAYS).fold(base, |r, i| if worth(&self.t[r]) > worth(&self.t[i]) { i } else { r });
        (i, self.t[i], false)
    }
    /// Do not overwrite a deeper record of the same position with a shallower one
    #[inline]
    pub fn store(&mut self, i: usize, key: u64, value: i32, pv: bool, bound: u8, depth: i32, mv16: u16, eval: i32) {
        let key32 = (key >> 32) as u32;
        let g = self.generation;
        let e = &mut self.t[i];
        let other = !e.used() || e.key != key32;
        if mv16 != 0 || other {
            e.mv = mv16;
        }
        let old_depth = if e.used() { e.depth as i32 + 3 } else { 0 };
        if bound == EXACT || other || depth + 3 + 2 * pv as i32 > old_depth - 4 || e.age(g) != 0 {
            *e = Entry { key: key32, mv: e.mv, value: value.clamp(-32_000, 32_000) as i16, eval: eval.clamp(-32_000, 32_000) as i16, depth: depth.clamp(-3, 127) as i8, flags: bound | (pv as u8) << 2 | g << 3 };
        } else if old_depth >= 8 && e.bound() != EXACT && (e.value as i32).abs() >= crate::search::MATE_BOUND {
            // Gradually reduce the depth of mate bounds, even deep ones, so they are easier to replace
            e.depth = (e.depth - 1).max(-3);
        }
    }
}
