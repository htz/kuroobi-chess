// Compresses nnue/net.bin into OUT_DIR/net.pack (format in src/unpack.rs).
// net.pack header: unpack buffer length u32, compressed data offset u32, compressed data length u32, unpacked length u32.
// The compressed data sits at [offset..offset+length]; the offset is chosen so unpacking forward in place never overwrites unread bytes
include!("src/unpack.rs");

fn main() {
    println!("cargo:rerun-if-changed=../nnue/net.bin");
    println!("cargo:rerun-if-changed=src/unpack.rs");
    let raw = std::fs::read("../nnue/net.bin").unwrap();
    assert!(raw.len() % 2 == 0 && raw.len() >= 32);
    assert!(&raw[..4] == b"KNQ2" && matches!(raw[16], 1 | 2 | 4) && raw[20] == 2, "unexpected net.bin layout (expected KNQ2, i16 weights)");
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let vals: Vec<u32> = raw[32..].chunks(2).map(|c| {
        let v = i16::from_le_bytes([c[0], c[1]]) as i32;
        ((v << 1) ^ (v >> 15)) as u32 & 0xffff
    }).collect();
    // Pack from the low bit up
    let mut out: Vec<u8> = raw[..32].to_vec();
    let (mut acc, mut nb) = (0u64, 0u32);
    let mut put = |out: &mut Vec<u8>, v: u64, n: u32| {
        acc |= v << nb;
        nb += n;
        while nb >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            nb -= 8;
        }
    };
    for blk in vals.chunks(64) {
        let k = (0..16u32).min_by_key(|&k| blk.iter().map(|&z| (z >> k) as u64 + 1 + k as u64).sum::<u64>()).unwrap();
        put(&mut out, k as u64, 4);
        for &z in blk {
            let mut q = z >> k;
            while q > 0 {
                let n = q.min(32);
                put(&mut out, (1u64 << n) - 1, n);
                q -= n;
            }
            put(&mut out, 0, 1);
            if k > 0 {
                put(&mut out, (z & ((1 << k) - 1)) as u64, k);
            }
        }
    }
    put(&mut out, 0, 7);
    // Simulate unpacking with the data at offset 0 and find the largest amount by which the write position passes the read position
    let len = out.len();
    let mut buf = vec![0u8; raw.len().max(len) + len];
    buf[raw.len().max(len)..].copy_from_slice(&out);
    let base = raw.len().max(len);
    let mut need = 0usize;
    unpack_in_place(&mut buf, base, len, raw.len(), &mut |w, r| {
        // At offset s the read position is s + (r - base). Require w <= s + (r - base)
        need = need.max(w.saturating_sub(r - base));
    });
    assert!(buf[..raw.len()] == raw[..], "unpacked weights do not match the original");
    let src = need.max(raw.len().saturating_sub(len)).next_multiple_of(16);
    let total = (src + len).next_multiple_of(16);
    // Unpack again in place at the chosen offset to confirm
    let mut b2 = vec![0u8; total];
    b2[src..src + len].copy_from_slice(&out);
    unpack_in_place(&mut b2, src, len, raw.len(), &mut |w, r| assert!(w <= r, "unpacking overwrites bytes before they are read"));
    assert!(b2[..raw.len()] == raw[..], "in-place unpacking does not match the original");
    let mut pack = Vec::new();
    for x in [total, src, len, raw.len()] {
        pack.extend_from_slice(&(x as u32).to_le_bytes());
    }
    pack.extend_from_slice(&out);
    std::fs::write(out_dir.join("net.pack"), pack).unwrap();
}
