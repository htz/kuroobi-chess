// Instruments WASM so that it counts instructions with the arena's weights (spec section 4).
// For each block delimited by control instructions (block, loop, if, else, end, br*, call*, return, unreachable),
// the block's total weight is added to the exported global __units at the block's start. Weights are integers in units of 1/4.
// memory.copy / memory.fill / memory.grow depend on size, so their weight is added at run time.
use std::collections::HashMap;
use wasm_encoder::reencode::{utils, Reencode, RoundtripReencoder};
use wasm_encoder::{ExportKind, Instruction as I};
use wasmparser::{Operator as O, Parser, Payload};

/// Table from spec section 4 (weight, instruction names ...). Instructions not listed weigh 1 (else and end weigh 0)
const TABLE: &[(f64, &str)] = &[
    (4.0, "call"),
    (27.25, "call_indirect"),
    (1.5, "f32.store f64.store"),
    (1.75, "v128.load v128.load8x8_s v128.load8x8_u v128.load16x4_s v128.load16x4_u v128.load32x2_s v128.load32x2_u v128.load8_splat v128.load16_splat v128.load32_splat v128.load64_splat v128.load32_zero v128.load64_zero"),
    (3.25, "v128.load8_lane v128.load16_lane v128.load32_lane v128.load64_lane"),
    (2.0, "v128.store v128.store8_lane v128.store16_lane v128.store32_lane v128.store64_lane"),
    (6.25, "v128.const"),
    (26.5, "i64.div_s i64.div_u i64.rem_s i64.rem_u"),
    (23.5, "f64.sqrt"),
    (16.0, "i32.div_s i32.div_u i32.rem_s i32.rem_u"),
    (14.0, "f32.sqrt"),
    (12.5, "f64.div"),
    (7.75, "f32.div"),
    (7.25, "i32.trunc_f64_u i32.trunc_sat_f64_u"),
    (5.5, "f32.min f64.min"),
    (4.75, "i32.trunc_sat_f64_s i64.trunc_f32_s i64.trunc_f64_s i64.trunc_sat_f32_s i64.trunc_sat_f64_s"),
    (4.5, "i32.trunc_f32_s i32.trunc_f32_u i32.trunc_f64_s i32.trunc_sat_f32_s i32.trunc_sat_f32_u"),
    (4.0, "f32.max"),
    (3.0, "f64.eq f64.max f64.ne"),
    (2.75, "f32.eq f32.ne"),
    (2.0, "f32.abs f32.ge f32.gt f32.le f32.lt f32.neg f64.abs f64.convert_i64_u f64.copysign f64.ge f64.gt f64.le f64.lt f64.neg"),
    (1.75, "f32.copysign i64.trunc_f32_u i64.trunc_f64_u i64.trunc_sat_f32_u i64.trunc_sat_f64_u"),
    (1.5, "f32.add f32.ceil f32.convert_i32_u f32.floor f32.mul f32.nearest f32.sub f32.trunc f64.add f64.ceil f64.convert_i32_u f64.floor f64.mul f64.nearest f64.sub f64.trunc i64.eq i64.ge_s i64.ge_u i64.gt_s i64.gt_u i64.le_s i64.le_u i64.lt_s i64.lt_u i64.ne"),
    (1.25, "f32.convert_i32_s f64.convert_i32_s f64.convert_i64_s f64.promote_f32 i32.eq i32.eqz i32.ge_s i32.ge_u i32.gt_s i32.gt_u i32.le_s i32.le_u i32.lt_s i32.lt_u i32.ne i32.rotl i32.rotr i32.shl i32.shr_s i32.shr_u i64.eqz i64.rotl i64.rotr i64.shl i64.shr_s i64.shr_u"),
    // SIMD
    (1.0, "i8x16.extract_lane_s i8x16.extract_lane_u i16x8.extract_lane_s i16x8.extract_lane_u i32x4.extract_lane i64x2.extract_lane f32x4.extract_lane f64x2.extract_lane f32x4.replace_lane f64x2.replace_lane f32x4.splat f64x2.splat"),
    (3.25, "i8x16.replace_lane i16x8.replace_lane i32x4.replace_lane i64x2.replace_lane"),
    (3.0, "i8x16.splat"),
    (2.75, "i16x8.splat i32x4.splat i64x2.splat"),
    (2.0, "i8x16.swizzle"),
    (88.0, "i8x16.add_sat_s i8x16.sub_sat_s"),
    (72.0, "i8x16.narrow_i16x8_s i8x16.narrow_i16x8_u"),
    (56.0, "f32x4.sqrt i8x16.bitmask"),
    (52.0, "i8x16.abs i8x16.add_sat_u i8x16.avgr_u i8x16.sub_sat_u"),
    (47.0, "f64x2.sqrt"),
    (44.0, "i16x8.add_sat_s i16x8.q15mulr_sat_s i16x8.sub_sat_s"),
    (36.0, "i16x8.narrow_i32x4_s i16x8.narrow_i32x4_u i8x16.all_true i8x16.max_s i8x16.max_u i8x16.min_s i8x16.min_u"),
    (31.0, "f32x4.div"),
    (28.0, "i16x8.bitmask"),
    (26.0, "i16x8.abs i16x8.add_sat_u i16x8.avgr_u i16x8.sub_sat_u"),
    (25.0, "f64x2.div"),
    (22.0, "f32x4.min"),
    (20.0, "i8x16.eq i8x16.ge_s i8x16.ge_u i8x16.gt_s i8x16.gt_u i8x16.le_s i8x16.le_u i8x16.lt_s i8x16.lt_u i8x16.ne i8x16.shl i8x16.shr_s i8x16.shr_u"),
    (18.0, "i16x8.all_true i16x8.max_s i16x8.max_u i16x8.min_s i16x8.min_u i32x4.trunc_sat_f32x4_s i32x4.trunc_sat_f32x4_u"),
    (16.0, "f32x4.max i8x16.add i8x16.neg i8x16.popcnt i8x16.sub"),
    (14.5, "i32x4.trunc_sat_f64x2_u_zero"),
    (14.0, "i32x4.bitmask"),
    (13.0, "i32x4.abs"),
    (12.0, "f32x4.pmax f32x4.pmin i32x4.dot_i16x8_s"),
    (11.0, "f32x4.eq f32x4.ne f64x2.min"),
    (10.0, "i16x8.eq i16x8.ge_s i16x8.ge_u i16x8.gt_s i16x8.gt_u i16x8.le_s i16x8.le_u i16x8.lt_s i16x8.lt_u i16x8.ne i16x8.shl i16x8.shr_s i16x8.shr_u"),
    (9.5, "i32x4.trunc_sat_f64x2_s_zero"),
    (9.0, "i32x4.all_true i32x4.max_s i32x4.max_u i32x4.min_s i32x4.min_u"),
    (8.0, "f32x4.abs f32x4.ge f32x4.gt f32x4.le f32x4.lt f32x4.neg i16x8.add i16x8.extadd_pairwise_i8x16_s i16x8.extadd_pairwise_i8x16_u i16x8.extmul_high_i8x16_s i16x8.extmul_high_i8x16_u i16x8.extmul_low_i8x16_s i16x8.extmul_low_i8x16_u i16x8.mul i16x8.neg i16x8.sub"),
    (7.0, "i64x2.abs i64x2.bitmask"),
    (6.0, "f32x4.add f32x4.ceil f32x4.convert_i32x4_u f32x4.floor f32x4.mul f32x4.nearest f32x4.sub f32x4.trunc f64x2.eq f64x2.max f64x2.ne f64x2.pmax f64x2.pmin"),
    (5.0, "f32x4.convert_i32x4_s i32x4.eq i32x4.ge_s i32x4.ge_u i32x4.gt_s i32x4.gt_u i32x4.le_s i32x4.le_u i32x4.lt_s i32x4.lt_u i32x4.ne i32x4.shl i32x4.shr_s i32x4.shr_u i64x2.all_true"),
    (4.0, "f64x2.abs f64x2.ge f64x2.gt f64x2.le f64x2.lt f64x2.neg i32x4.add i32x4.extadd_pairwise_i16x8_s i32x4.extadd_pairwise_i16x8_u i32x4.extmul_high_i16x8_s i32x4.extmul_high_i16x8_u i32x4.extmul_low_i16x8_s i32x4.extmul_low_i16x8_u i32x4.mul i32x4.neg i32x4.sub v128.andnot"),
    (3.0, "f64x2.add f64x2.ceil f64x2.convert_low_i32x4_u f64x2.floor f64x2.mul f64x2.nearest f64x2.sub f64x2.trunc i64x2.eq i64x2.ge_s i64x2.gt_s i64x2.le_s i64x2.lt_s i64x2.ne"),
    (2.5, "f64x2.convert_low_i32x4_s f64x2.promote_low_f32x4 i64x2.shl i64x2.shr_s i64x2.shr_u v128.any_true"),
    (2.0, "f32x4.demote_f64x2_zero i64x2.add i64x2.extend_high_i32x4_s i64x2.extend_high_i32x4_u i64x2.extend_low_i32x4_s i64x2.extend_low_i32x4_u i64x2.extmul_high_i32x4_s i64x2.extmul_high_i32x4_u i64x2.extmul_low_i32x4_s i64x2.extmul_low_i32x4_u i64x2.mul i64x2.neg i64x2.sub v128.and v128.not v128.or v128.xor"),
    // bitselect is i64 and + xor + and + or, twice
    (8.0, "v128.bitselect"),
];

/// Normalized instruction name for matching (lowercase, without . and _). Matches wasmparser Operator names
fn key(s: &str) -> String {
    s.chars().filter(|c| *c != '.' && *c != '_').flat_map(|c| c.to_lowercase()).collect()
}

/// Returns the weight in units of 1/4
fn weight_q(op: &O, table: &HashMap<String, u64>) -> u64 {
    match op {
        O::Else | O::End => 0,
        O::I8x16Shuffle { lanes } => shuffle_q(lanes),
        _ => {
            let dbg = format!("{op:?}");
            let name: String = dbg.chars().take_while(|c| c.is_alphanumeric()).collect();
            *table.get(&name.to_lowercase()).unwrap_or(&4)
        }
    }
}

/// Weight of i8x16.shuffle (depends on the lane pattern)
fn shuffle_q(l: &[u8; 16]) -> u64 {
    let ident = (0..16).all(|i| l[i] as usize == i);
    let blend = (0..16).all(|i| l[i] as usize % 16 == i);
    // Whether it moves whole 32-bit lanes
    let words: Option<Vec<u8>> = (0..4)
        .map(|w| {
            let b = l[w * 4];
            (b % 4 == 0 && (1..4).all(|k| l[w * 4 + k] == b + k as u8)).then_some(b / 4)
        })
        .collect();
    let from = |x: u8| x / 16; // 0: first input, 1: second input
    let unpack = |sz: usize| {
        // Interleave the two inputs in 8- or 16-bit units (low halves or high halves)
        [0usize, 8].iter().any(|&base| {
            (0..16).all(|i| {
                let e = i / sz; // element index
                let src = if e % 2 == 0 { 0 } else { 16 };
                l[i] as usize == src + base + (e / 2) * sz + i % sz
            })
        })
    };
    let one_input = l.iter().all(|&x| from(x) == from(l[0]));
    let q = if ident || blend || unpack(1) || unpack(2) {
        4
    } else if let Some(w) = &words {
        let one = w.iter().all(|&x| x / 4 == w[0] / 4);
        let shufps = w[0] / 4 == w[1] / 4 && w[2] / 4 == w[3] / 4;
        if one || shufps { 4 } else { 9 }
    } else if (1..16).all(|i| l[i] == l[0] + i as u8) {
        6 // alignr
    } else if (0..16).all(|i| l[i] == l[i % 2] && l[1] == l[0] + 1 && l[0] % 2 == 0) {
        6 // 16-bit broadcast
    } else if l.iter().all(|&x| x == l[0]) {
        10 // 8-bit broadcast
    } else if one_input {
        25
    } else {
        51
    };
    q
}

/// Whether this is a control instruction that ends a block
fn is_boundary(op: &O) -> bool {
    matches!(
        op,
        O::Block { .. }
            | O::Loop { .. }
            | O::If { .. }
            | O::Else
            | O::End
            | O::Br { .. }
            | O::BrIf { .. }
            | O::BrTable { .. }
            | O::Return
            | O::Call { .. }
            | O::CallIndirect { .. }
            | O::Unreachable
    )
}

struct Meter {
    table: HashMap<String, u64>,
    /// Parameter count of each defined function
    params: Vec<u32>,
    next_func: usize,
    /// Global index of __units
    global: u32,
    /// Whether to profile per function (if so, function k's weight is also added to global + 1 + k)
    prof: bool,
    /// Name substring of functions to profile per block (WASIHOST_BPROF)
    bpat: Option<String>,
    fnames: Vec<String>,
    /// First global for per-block profiling, and the blocks created (function name, first and last op index)
    bbase: u32,
    blocks: Vec<(String, usize, usize)>,
    /// Number of blocks to profile (counted in advance)
    nblocks: u32,
}

/// Split an instruction sequence into blocks (each up to a control instruction)
fn split_blocks(ops: &[wasmparser::Operator]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < ops.len() {
        let mut j = i;
        while j < ops.len() && !is_boundary(&ops[j]) {
            j += 1;
        }
        let end = j.min(ops.len() - 1);
        v.push((i, end));
        i = end + 1;
    }
    v
}

impl Meter {
    fn add_const(&self, out: &mut Vec<I<'static>>, q: u64) {
        out.push(I::GlobalGet(self.global));
        out.push(I::I64Const(q as i64));
        out.push(I::I64Add);
        out.push(I::GlobalSet(self.global));
        if self.prof {
            let g = self.global + self.next_func as u32; // next_func was already incremented when the body was started
            out.push(I::GlobalGet(g));
            out.push(I::I64Const(q as i64));
            out.push(I::I64Add);
            out.push(I::GlobalSet(g));
        }
    }
}

impl Reencode for Meter {
    type Error = std::convert::Infallible;

    fn parse_global_section(
        &mut self,
        globals: &mut wasm_encoder::GlobalSection,
        section: wasmparser::GlobalSectionReader<'_>,
    ) -> Result<(), wasm_encoder::reencode::Error<Self::Error>> {
        utils::parse_global_section(self, globals, section)?;
        let n = if self.prof { 1 + self.params.len() } else { 1 } + self.nblocks as usize;
        for _ in 0..n {
            globals.global(wasm_encoder::GlobalType { val_type: wasm_encoder::ValType::I64, mutable: true, shared: false }, &wasm_encoder::ConstExpr::i64_const(0));
        }
        Ok(())
    }

    fn parse_export_section(
        &mut self,
        exports: &mut wasm_encoder::ExportSection,
        section: wasmparser::ExportSectionReader<'_>,
    ) -> Result<(), wasm_encoder::reencode::Error<Self::Error>> {
        utils::parse_export_section(self, exports, section)?;
        exports.export("__units", ExportKind::Global, self.global);
        if self.prof {
            for k in 0..self.params.len() {
                exports.export(&format!("__f{k}"), ExportKind::Global, self.global + 1 + k as u32);
            }
        }
        for b in 0..self.nblocks {
            exports.export(&format!("__b{b}"), ExportKind::Global, self.bbase + b);
        }
        Ok(())
    }

    fn parse_function_body(
        &mut self,
        code: &mut wasm_encoder::CodeSection,
        func: wasmparser::FunctionBody<'_>,
    ) -> Result<(), wasm_encoder::reencode::Error<Self::Error>> {
        // Add one scratch i32 local (holds the size for memory.copy etc.)
        let mut locals = Vec::new();
        let mut nloc = 0u32;
        for pair in func.get_locals_reader()? {
            let (cnt, ty) = pair?;
            nloc += cnt;
            locals.push((cnt, self.val_type(ty)?));
        }
        let tmp = self.params[self.next_func] + nloc;
        let fname = self.fnames[self.next_func].clone();
        let bmatch = self.bpat.as_ref().map_or(false, |p| fname.contains(p.as_str()));
        self.next_func += 1;
        locals.push((1, wasm_encoder::ValType::I32));
        let mut f = wasm_encoder::Function::new(locals);

        let mut ops = Vec::new();
        let mut reader = func.get_operators_reader()?;
        while !reader.eof() {
            ops.push(reader.read()?);
        }
        let mut i = 0;
        while i < ops.len() {
            // Block [i, j]: everything up to a control instruction
            let mut j = i;
            while j < ops.len() && !is_boundary(&ops[j]) {
                j += 1;
            }
            let end = j.min(ops.len() - 1);
            let q: u64 = ops[i..=end].iter().map(|op| weight_q(op, &self.table)).sum();
            let mut pre = Vec::new();
            if q > 0 {
                self.add_const(&mut pre, q);
            }
            if bmatch {
                let g = self.bbase + self.blocks.len() as u32;
                pre.push(I::GlobalGet(g));
                pre.push(I::I64Const(q as i64));
                pre.push(I::I64Add);
                pre.push(I::GlobalSet(g));
                self.blocks.push((fname.clone(), i, end));
            }
            for ins in pre {
                f.instruction(&ins);
            }
            for op in &ops[i..=end] {
                match op {
                    // Add by size n (top of stack): copy/fill 1/4 per 2 bytes, grow 8192 per page
                    O::MemoryCopy { .. } | O::MemoryFill { .. } | O::MemoryGrow { .. } => {
                        let grow = matches!(op, O::MemoryGrow { .. });
                        f.instruction(&I::LocalTee(tmp));
                        f.instruction(&I::GlobalGet(self.global));
                        f.instruction(&I::LocalGet(tmp));
                        f.instruction(&I::I64ExtendI32U);
                        if grow {
                            f.instruction(&I::I64Const(8192 * 4));
                            f.instruction(&I::I64Mul);
                        } else {
                            f.instruction(&I::I64Const(1));
                            f.instruction(&I::I64ShrU);
                        }
                        f.instruction(&I::I64Add);
                        f.instruction(&I::GlobalSet(self.global));
                        // The per-call 8 for copy/fill (not in the table, so the block weight already counts it as 1)
                        if !grow {
                            f.instruction(&I::GlobalGet(self.global));
                            f.instruction(&I::I64Const(7 * 4));
                            f.instruction(&I::I64Add);
                            f.instruction(&I::GlobalSet(self.global));
                        }
                    }
                    _ => {}
                }
                f.instruction(&self.instruction(op.clone())?);
            }
            i = end + 1;
        }
        code.function(&f);
        Ok(())
    }
}

/// Instrument the WASM. The counted weight goes into the exported global __units (in units of 1/4)
pub fn instrument(wasm: &[u8], prof: bool) -> wasmtime::Result<(Vec<u8>, Vec<String>, Vec<(String, usize, usize)>)> {
    let mut table = HashMap::new();
    for (w, names) in TABLE {
        for n in names.split_whitespace() {
            table.insert(key(n), (w * 4.0).round() as u64);
        }
    }
    // First collect function types and the number of globals
    let mut types: Vec<u32> = Vec::new();
    let mut params = Vec::new();
    let mut nglobals = 0u32;
    let mut nimports = 0u32;
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut bodies = Vec::new();
    for p in Parser::new(0).parse_all(wasm) {
        match p? {
            Payload::TypeSection(r) => {
                for rg in r {
                    for t in rg?.into_types() {
                        types.push(t.unwrap_func().params().len() as u32);
                    }
                }
            }
            Payload::ImportSection(r) => {
                for imp in r.into_imports() {
                    match imp?.ty {
                        wasmparser::TypeRef::Global(_) => nglobals += 1,
                        wasmparser::TypeRef::Func(_) => nimports += 1,
                        _ => {}
                    }
                }
            }
            Payload::FunctionSection(r) => {
                for t in r {
                    params.push(types[t? as usize]);
                }
            }
            Payload::GlobalSection(r) => nglobals += r.count(),
            Payload::CodeSectionEntry(b) => bodies.push(b),
            Payload::CustomSection(c) => {
                if let wasmparser::KnownCustom::Name(nr) = c.as_known() {
                    for n in nr.flatten() {
                        if let wasmparser::Name::Function(m) = n {
                            for x in m.into_iter().flatten() {
                                names.insert(x.index, x.name.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let fnames: Vec<String> = (0..params.len() as u32).map(|k| names.get(&(k + nimports)).cloned().unwrap_or_else(|| format!("f{}", k + nimports))).collect();
    let bpat = std::env::var("WASIHOST_BPROF").ok();
    let mut nblocks = 0u32;
    if let Some(pat) = &bpat {
        for (k, b) in bodies.iter().enumerate() {
            if fnames[k].contains(pat.as_str()) {
                let mut r = b.get_operators_reader()?;
                let mut ops = Vec::new();
                while !r.eof() {
                    ops.push(r.read()?);
                }
                nblocks += split_blocks(&ops).len() as u32;
            }
        }
    }
    let bbase = nglobals + 1 + if prof { params.len() as u32 } else { 0 };
    let mut m = Meter { table, params, next_func: 0, global: nglobals, prof, bpat, fnames: fnames.clone(), bbase, blocks: Vec::new(), nblocks };
    let mut module = wasm_encoder::Module::new();
    m.parse_core_module(&mut module, Parser::new(0), wasm).map_err(|e| wasmtime::Error::msg(format!("{e:?}")))?;
    assert_eq!(m.blocks.len() as u32, nblocks);
    let _ = RoundtripReencoder;
    Ok((module.finish(), fnames, m.blocks))
}

/// Print the weighted instruction sequence of functions whose name contains pat (for investigation)
pub fn dump(wasm: &[u8], pat: &str) -> wasmtime::Result<()> {
    let mut table = HashMap::new();
    for (w, names) in TABLE {
        for n in names.split_whitespace() {
            table.insert(key(n), (w * 4.0).round() as u64);
        }
    }
    let mut nimports = 0u32;
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut bodies = Vec::new();
    for p in Parser::new(0).parse_all(wasm) {
        match p? {
            Payload::ImportSection(r) => {
                for imp in r.into_imports() {
                    if let wasmparser::TypeRef::Func(_) = imp?.ty {
                        nimports += 1;
                    }
                }
            }
            Payload::CodeSectionEntry(b) => bodies.push(b),
            Payload::CustomSection(c) => {
                if let wasmparser::KnownCustom::Name(nr) = c.as_known() {
                    for n in nr.flatten() {
                        if let wasmparser::Name::Function(m) = n {
                            for x in m.into_iter().flatten() {
                                names.insert(x.index, x.name.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for (k, b) in bodies.iter().enumerate() {
        let name = names.get(&(k as u32 + nimports)).cloned().unwrap_or_default();
        if !name.contains(pat) {
            continue;
        }
        println!("== {} {name}", k as u32 + nimports);
        let mut r = b.get_operators_reader()?;
        let mut total = 0;
        while !r.eof() {
            let op = r.read()?;
            let q = weight_q(&op, &table);
            total += q;
            println!("{:6.2} {:?}", q as f64 / 4.0, op);
        }
        println!("total {:.2}", total as f64 / 4.0);
    }
    Ok(())
}
