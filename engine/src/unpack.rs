// Weight unpacking (include!d from both build.rs and nnue.rs).
// Format: the first 32 bytes are stored as is. The rest is a sequence of i16 split into groups of 64; each group stores
// k (4 bits) and the Rice code of each zigzag-encoded value z (z >> k ones, a 0, then the low k bits of z), packed from the low bit up.
// Unpacks the compressed data in buf[src..src + len] into buf[..out_len]. If src > 0, it unpacks forward within the same array
// (build.rs picks a src that never overwrites unread bytes). seen(end of write position, read position) is for checking
fn unpack_in_place(buf: &mut [u8], src: usize, len: usize, out_len: usize, seen: &mut dyn FnMut(usize, usize)) {
    for i in 0..32 {
        buf[i] = buf[src + i];
    }
    seen(32, src + 32);
    let end = src + len;
    let mut rp = src + 32;
    let mut acc: u64 = 0;
    let mut nb: u32 = 0;
    let mut wp = 32;
    // Read n bits
    macro_rules! bits {
        ($n:expr) => {{
            let n: u32 = $n;
            while nb < n {
                let b = if rp < end { buf[rp] } else { 0 };
                rp += 1;
                acc |= (b as u64) << nb;
                nb += 8;
            }
            let v = (acc & ((1u64 << n) - 1)) as u32;
            acc >>= n;
            nb -= n;
            v
        }};
    }
    while wp < out_len {
        let k = bits!(4);
        let mut i = 0;
        while i < 64 && wp < out_len {
            let mut q: u32 = 0;
            while bits!(1) == 1 {
                q += 1;
            }
            let z = (q << k) | if k > 0 { bits!(k) } else { 0 };
            let v = ((z >> 1) as i32 ^ -((z & 1) as i32)) as i16;
            let b = v.to_le_bytes();
            seen(wp + 2, rp);
            buf[wp] = b[0];
            buf[wp + 1] = b[1];
            wp += 2;
            i += 1;
        }
    }
}
