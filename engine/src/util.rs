//! Arrays and vectors without bounds checks. The caller guarantees indices are in range
//! (debug builds check with debug_assert; run the verify tool in a debug build to confirm)
use core::ops::{Deref, DerefMut, Index, IndexMut};

/// Fixed-size array. `t[i]` skips the bounds check
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct Tbl<T, const N: usize>(pub [T; N]);

impl<T, const N: usize> Index<usize> for Tbl<T, N> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < N, "index {i} out of range (length {N})");
        // SAFETY: the caller guarantees i < N
        unsafe { self.0.get_unchecked(i) }
    }
}
impl<T, const N: usize> IndexMut<usize> for Tbl<T, N> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < N, "index {i} out of range (length {N})");
        // SAFETY: the caller guarantees i < N
        unsafe { self.0.get_unchecked_mut(i) }
    }
}

/// Vec. `v[i]` skips the bounds check. Everything else behaves like Vec
#[derive(Clone)]
pub struct UVec<T>(pub Vec<T>);

impl<T> Index<usize> for UVec<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len(), "index {i} out of range (length {})", self.0.len());
        // SAFETY: the caller guarantees i < len
        unsafe { self.0.get_unchecked(i) }
    }
}
impl<T> IndexMut<usize> for UVec<T> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < self.0.len(), "index {i} out of range (length {})", self.0.len());
        // SAFETY: the caller guarantees i < len
        unsafe { self.0.get_unchecked_mut(i) }
    }
}
impl<T> Deref for UVec<T> {
    type Target = Vec<T>;
    #[inline(always)]
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T> DerefMut for UVec<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}
