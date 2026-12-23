// Host that runs a WASI (preview1) UCI engine, using the number of executed WASM instructions as the clock.
// As in the tinyai.run arena, clock_time_get returns "instructions used x memory-occupancy weight / 40 billion per second".
// The weight follows the spec formula (16MiB + M) / 17MiB (1 if M <= 1MiB). For chess, M is the linear memory plus the code part
// (WASM size minus data and custom sections), rounded up to 64KiB, scaled by 182,250 / 56,088 and rounded up to 64KiB again.
// Stdin/stdout are passed straight to the engine, so to a referee it looks like an ordinary UCI engine.
// Usage: wasihost <engine.wasm> [--report] [--enforce]
//   --report: on exit, print the instructions used and the weighted time to stderr
//   --enforce: stop the engine (exit code 1) when a turn runs over its limit, as the arena does. The limit is the value of
//              `go movetime <ms>` for a turn that received one, and 200 ms for the other turns (startup, uci, isready)
// Instructions are counted with the weights of spec section 4 (call 4, division 16, SIMD per lane, etc.); meter.rs instruments the WASM.
use std::io::{Read, Write};
use wasmtime::*;
mod meter;
mod strip;

/// Instructions per nanosecond (40 billion per second)
const UNITS_PER_NS: u64 = 40;

struct Host {
    rng: u64,
    /// Size of the WASM code part (bytes)
    code_bytes: u64,
    /// Instructions used when the clock was last advanced
    last_used: u64,
    /// Total weighted instructions used (this is the clock)
    charged: f64,
    /// charged at the return from the last stdin read (start of the turn)
    turn_start: f64,
    /// Weighted time per turn (ms); --report prints the max and median
    turns: Vec<f64>,
    /// Stop the engine when a turn runs over its limit
    enforce: bool,
    /// Limit of the current turn (ms)
    limit_ms: f64,
}

/// Limit of a turn without `go movetime` (startup, uci, isready)
const HANDSHAKE_MS: f64 = 200.0;

/// The value of `movetime` in the input, if any
fn movetime(input: &[u8]) -> Option<f64> {
    let s = std::str::from_utf8(input).ok()?;
    let mut w = s.split_whitespace().skip_while(|&x| x != "movetime");
    w.nth(1)?.parse().ok()
}

/// Memory after the conversion by the size of the game (chess), in bytes. mem_bytes is the linear memory size
fn occupied(mem_bytes: u64, code_bytes: u64) -> u64 {
    const PAGE: u64 = 65536;
    let m = (mem_bytes + code_bytes).div_ceil(PAGE) * PAGE;
    (m * 182_250).div_ceil(56_088).div_ceil(PAGE) * PAGE
}

/// Memory-occupancy weight (chess)
fn weight(mem_bytes: u64, code_bytes: u64) -> f64 {
    let mib = occupied(mem_bytes, code_bytes) as f64 / 1048576.0;
    if mib <= 1.0 { 1.0 } else { (16.0 + mib) / 17.0 }
}

/// Advance the used instruction count to `used`, adding the delta times the current memory weight to the clock
fn advance(h: &mut Host, used: u64, mem_bytes: u64) {
    // WASIHOST_ODDS=<factor> makes this engine's clock run that many times slower (time odds for test opponents)
    static ODDS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let odds = *ODDS.get_or_init(|| std::env::var("WASIHOST_ODDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0));
    h.charged += (used - h.last_used) as f64 * weight(mem_bytes, h.code_bytes) / odds;
    h.last_used = used;
}

/// Size of the WASM code part: the header plus all sections other than data and custom (including section headers)
fn code_part(wasm: &[u8]) -> u64 {
    let mut p = 8;
    let mut total = 8u64;
    let leb = |p: &mut usize| -> u64 {
        let (mut v, mut sh) = (0u64, 0);
        loop {
            let b = wasm[*p];
            *p += 1;
            v |= ((b & 127) as u64) << sh;
            if b < 128 {
                return v;
            }
            sh += 7;
        }
    };
    while p < wasm.len() {
        let start = p;
        let id = wasm[p];
        p += 1;
        let len = leb(&mut p) as usize;
        if id != 0 && id != 11 {
            total += (p - start + len) as u64;
        }
        p += len;
    }
    total
}

/// Instructions used so far (the meter's __units counts in quarters)
fn used_units(caller: &mut Caller<'_, Host>) -> Result<u64> {
    let g = caller.get_export("__units").and_then(|e| e.into_global()).ok_or_else(|| Error::msg("__units not found"))?;
    Ok(g.get(&mut *caller).i64().unwrap_or(0) as u64 / 4)
}

fn mem<'a>(caller: &'a mut Caller<'_, Host>) -> Result<(&'a mut [u8], &'a mut Host)> {
    let m = caller.get_export("memory").and_then(|e| e.into_memory()).ok_or_else(|| Error::msg("memory not found"))?;
    Ok(m.data_and_store_mut(caller))
}
fn rd32(d: &[u8], p: usize) -> usize {
    u32::from_le_bytes(d[p..p + 4].try_into().unwrap()) as usize
}
fn wr32(d: &mut [u8], p: usize, v: u32) {
    d[p..p + 4].copy_from_slice(&v.to_le_bytes());
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let report = args.iter().any(|a| a == "--report");
    let enforce = args.iter().any(|a| a == "--enforce");
    // Usage: wasihost <in.wasm> --strip-zeros <out.wasm>  writes the WASM with zero runs removed from the data section
    if let Some(i) = args.iter().position(|a| a == "--strip-zeros") {
        let out = strip::strip_zeros(&std::fs::read(&args[1])?)?;
        std::fs::write(&args[i + 1], &out)?;
        eprintln!("{} -> {} bytes", std::fs::metadata(&args[1])?.len(), out.len());
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--dump") {
        return meter::dump(&std::fs::read(&args[1])?, &args[i + 1]);
    }
    let engine = Engine::new(&Config::new())?;
    let bytes = std::fs::read(&args[1])?;
    let prof = std::env::var("WASIHOST_PROF").is_ok();
    let (metered, fnames, blocks) = meter::instrument(&bytes, prof)?;
    let module = Module::new(&engine, metered)?;
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 ^ (std::process::id() as u64) << 32;
    let mut store = Store::new(&engine, Host { rng: seed | 1, code_bytes: code_part(&bytes), last_used: 0, charged: 0.0, turn_start: 0.0, turns: Vec::new(), enforce, limit_ms: HANDSHAKE_MS });
    let mut linker: Linker<Host> = Linker::new(&engine);
    let w = "wasi_snapshot_preview1";

    linker.func_wrap(w, "clock_time_get", |mut caller: Caller<'_, Host>, _id: i32, _precision: i64, out: i32| -> Result<i32> {
        let used = used_units(&mut caller)?;
        let (d, h) = mem(&mut caller)?;
        advance(h, used, d.len() as u64);
        let ns = h.charged as u64 / UNITS_PER_NS;
        d[out as usize..out as usize + 8].copy_from_slice(&ns.to_le_bytes());
        Ok(0)
    })?;
    linker.func_wrap(w, "random_get", |mut caller: Caller<'_, Host>, buf: i32, len: i32| -> Result<i32> {
        let (d, h) = mem(&mut caller)?;
        for i in 0..len as usize {
            h.rng ^= h.rng << 13;
            h.rng ^= h.rng >> 7;
            h.rng ^= h.rng << 17;
            d[buf as usize + i] = (h.rng >> 24) as u8;
        }
        Ok(0)
    })?;
    linker.func_wrap(w, "environ_sizes_get", |mut caller: Caller<'_, Host>, count: i32, size: i32| -> Result<i32> {
        let (d, _) = mem(&mut caller)?;
        wr32(d, count as usize, 0);
        wr32(d, size as usize, 0);
        Ok(0)
    })?;
    linker.func_wrap(w, "environ_get", |_: Caller<'_, Host>, _: i32, _: i32| -> Result<i32> { Ok(0) })?;
    linker.func_wrap(w, "fd_write", |mut caller: Caller<'_, Host>, fd: i32, iovs: i32, n: i32, nwritten: i32| -> Result<i32> {
        let (d, _) = mem(&mut caller)?;
        let mut total = 0;
        for i in 0..n as usize {
            let p = rd32(d, iovs as usize + i * 8);
            let l = rd32(d, iovs as usize + i * 8 + 4);
            if fd == 1 {
                let mut o = std::io::stdout().lock();
                o.write_all(&d[p..p + l])?;
                o.flush()?;
            } else {
                std::io::stderr().write_all(&d[p..p + l])?;
            }
            total += l;
        }
        wr32(d, nwritten as usize, total as u32);
        Ok(0)
    })?;
    linker.func_wrap(w, "fd_read", |mut caller: Caller<'_, Host>, fd: i32, iovs: i32, n: i32, nread: i32| -> Result<i32> {
        let (d, _) = mem(&mut caller)?;
        if fd != 0 || n == 0 {
            wr32(d, nread as usize, 0);
            return Ok(0);
        }
        // Record the time up to the end of the turn (where the next input is awaited)
        let used = used_units(&mut caller)?;
        let (d, h) = mem(&mut caller)?;
        advance(h, used, d.len() as u64);
        let turn = h.charged - h.turn_start;
        h.turns.push(turn / 4e7);
        if h.enforce && turn > h.limit_ms * 4e7 {
            eprintln!("wasihost: time limit exceeded ({:.2}ms > {}ms)", turn / 4e7, h.limit_ms);
            std::process::exit(1);
        }
        // Read whatever has arrived into the first buffer only (block if nothing yet)
        let p = rd32(d, iovs as usize);
        let l = rd32(d, iovs as usize + 4);
        let got = std::io::stdin().lock().read(&mut d[p..p + l])?;
        wr32(d, nread as usize, got as u32);
        h.limit_ms = movetime(&d[p..p + got]).unwrap_or(HANDSHAKE_MS);
        h.turn_start = h.charged;
        Ok(0)
    })?;
    linker.func_wrap(w, "proc_exit", |_: Caller<'_, Host>, code: i32| -> Result<()> { Err(Error::msg(format!("proc_exit {code}"))) })?;

    let instance = linker.instantiate(&mut store, &module)?;
    let start = instance.get_typed_func::<(), ()>(&mut store, "_start")?;
    let r = start.call(&mut store, ());
    let used = instance.get_global(&mut store, "__units").map_or(0, |g| g.get(&mut store).i64().unwrap_or(0) as u64 / 4);
    if report {
        let m = instance.get_memory(&mut store, "memory").map(|m| m.data_size(&store) as u64).unwrap_or(0);
        let code = store.data().code_bytes;
        advance(store.data_mut(), used, m);
        eprintln!("memory {:.1}KiB (linear memory {:.1} + code {:.1}) counted as {}KiB weight {:.4} weighted time {:.1}ms", (m + code) as f64 / 1024.0, m as f64 / 1024.0, code as f64 / 1024.0, occupied(m, code) / 1024, weight(m, code), store.data().charged / 4e7);
        // The stack sits at the bottom of the memory and grows down: its lowest byte ever written shows how much was used
        if std::env::var("WASIHOST_STACK").is_ok() {
            if let Some(mem) = instance.get_memory(&mut store, "memory") {
                let low = mem.data(&store).iter().position(|&b| b != 0).unwrap_or(0);
                eprintln!("stack: lowest byte written at {low}");
            }
        }
        // Times of turns over 1ms (turns that searched)
        let mut t: Vec<f64> = store.data().turns.iter().copied().filter(|&x| x > 1.0).collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !t.is_empty() {
            eprintln!("turns {}: max {:.2}ms median {:.2}ms", t.len(), t[t.len() - 1], t[t.len() / 2]);
        }
        eprintln!("units {used}");
    }
    if prof {
        // Print per-function weights (self only, excluding callees), largest first
        let mut v: Vec<(u64, &String)> = fnames.iter().enumerate().filter_map(|(k, n)| instance.get_global(&mut store, &format!("__f{k}")).map(|g| (g.get(&mut store).i64().unwrap_or(0) as u64 / 4, n))).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        let total: u64 = v.iter().map(|x| x.0).sum();
        for (u, n) in v.iter().take(40) {
            eprintln!("prof {:6.2}% {:>14} {}", *u as f64 * 100.0 / total as f64, u, n);
        }
    }
    if !blocks.is_empty() {
        // Print per-block weights, largest first (op indices are --dump line numbers, 0-based)
        let total = used.max(1);
        let mut v: Vec<(u64, usize)> = (0..blocks.len()).filter_map(|b| instance.get_global(&mut store, &format!("__b{b}")).map(|g| (g.get(&mut store).i64().unwrap_or(0) as u64 / 4, b))).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        for (u, b) in v.iter().take(60) {
            let (n, i, j) = &blocks[*b];
            eprintln!("bprof {:6.2}% {:>12} {} op {}..{}", *u as f64 * 100.0 / total as f64, u, n, i, j);
        }
    }
    if let Err(e) = r {
        let msg = format!("{e:?}");
        if !msg.contains("proc_exit 0") {
            eprintln!("wasihost: {msg}");
            std::process::exit(1);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the spec: free up to 4 pages, 1.004 at 5 pages, and the rows of the chess table
    #[test]
    fn chess_weight() {
        const PAGE: u64 = 65536;
        assert_eq!(weight(4 * PAGE, 0), 1.0);
        assert!((weight(4 * PAGE, 1) - 1.004).abs() < 0.0005);
        for (mib, w) in [(0.62, 1.06), (1.23, 1.18), (2.46, 1.41), (4.92, 1.88), (9.85, 2.82)] {
            let got = weight((mib * 1048576.0) as u64, 0);
            // The table gives both columns to two decimals, and the size is rounded up to pages twice
            assert!((got - w).abs() < 0.015, "{mib} MiB: {got} != {w}");
        }
    }

    #[test]
    fn movetime_value() {
        assert_eq!(movetime(b"position startpos moves e2e4\ngo movetime 100\n"), Some(100.0));
        assert_eq!(movetime(b"isready\n"), None);
    }
}
