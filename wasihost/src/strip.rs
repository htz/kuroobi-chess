// Remove runs of zeros from the WASM data section (linear memory starts zeroed, so behavior is unchanged).
// Split data segments wherever MIN_RUN or more zero bytes occur in a row. Other sections are copied as is
use wasmparser::{DataKind, Operator, Parser, Payload};

const MIN_RUN: usize = 64;

struct Seg {
    mem: u32,
    off: u32,
    bytes: Vec<u8>,
}

pub fn strip_zeros(wasm: &[u8]) -> wasmtime::Result<Vec<u8>> {
    // Pass 1: read and split the data segments
    let mut segs: Vec<Seg> = Vec::new();
    for p in Parser::new(0).parse_all(wasm) {
        if let Payload::DataSection(r) = p? {
            for d in r {
                let d = d?;
                let DataKind::Active { memory_index, offset_expr } = d.kind else {
                    wasmtime::bail!("passive data segments are not supported");
                };
                let mut ops = offset_expr.get_operators_reader();
                let Operator::I32Const { value } = ops.read()? else {
                    wasmtime::bail!("data segment offset is not an i32.const");
                };
                let b = d.data;
                let mut i = 0;
                while i < b.len() {
                    // From the first nonzero byte up to the next run of MIN_RUN or more zeros
                    while i < b.len() && b[i] == 0 {
                        i += 1;
                    }
                    if i >= b.len() {
                        break;
                    }
                    let start = i;
                    let mut end = i;
                    while i < b.len() {
                        if b[i] != 0 {
                            i += 1;
                            end = i;
                        } else {
                            let z = b[i..].iter().take_while(|&&x| x == 0).count();
                            if z >= MIN_RUN || i + z == b.len() {
                                i += z;
                                break;
                            }
                            i += z;
                        }
                    }
                    segs.push(Seg { mem: memory_index, off: value as u32 + start as u32, bytes: b[start..end].to_vec() });
                }
            }
        }
    }
    // Pass 2: copy sections, rebuilding only the data and data-count sections
    let mut m = wasm_encoder::Module::new();
    for p in Parser::new(0).parse_all(wasm) {
        let p = p?;
        match &p {
            Payload::DataSection(_) => {
                let mut ds = wasm_encoder::DataSection::new();
                for s in &segs {
                    ds.active(s.mem, &wasm_encoder::ConstExpr::i32_const(s.off as i32), s.bytes.iter().copied());
                }
                m.section(&ds);
            }
            Payload::DataCountSection { .. } => {
                m.section(&wasm_encoder::DataCountSection { count: segs.len() as u32 });
            }
            _ => {
                if let Some((id, range)) = p.as_section() {
                    m.section(&wasm_encoder::RawSection { id, data: &wasm[range.start as usize..range.end as usize] });
                }
            }
        }
    }
    Ok(m.finish())
}
