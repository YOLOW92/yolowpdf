//! 自研 RFC 1951 / RFC 1950 Inflate（PDF `FlateDecode` 专用高速解码器）。
//!
//! 架构参考 `libdeflate`（Eric Biggers）与 Fabian Giesen Variant-4 64-bit 位缓冲：
//! - **64-bit Variant-4 无分支位流预取**：热循环单次非对齐 64-bit 加载覆盖 ≥ 57 位，一次连续解出
//!   最多 3 个字面量或完整的最长匹配（15+5+15+13 = 48 位）；
//! - **11-bit / 9-bit 自适应根表 + 子表规范哈夫曼**：单 `u32` 打包标志位、基值与额外位数；
//! - **零清零直写 + 16 B wildcopy + `STEP16` 短周期倍增展开**；
//! - **PDF 容错与预算**：与 pdf.js / MuPDF 一致，校验和错误或流截断时保留已解出的合法字节，
//!   超过 `limit` 在分配前严格报 `TooLarge`，并支持 Type1 `FontFile` 前缀早停（`early_stop`）。

use std::mem::MaybeUninit;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InflateError {
    TooLarge,
}

const LITLEN_BITS: u32 = 11;
const LITLEN_TABLE_CAP: usize = 3072;
const DIST_BITS: u32 = 9;
const DIST_TABLE_CAP: usize = 1024;

const LL_LIT: u32 = 1 << 31;
const LL_LEN: u32 = 1 << 30;
const LL_EOB: u32 = 1 << 29;
const LL_SUB: u32 = 1 << 28;
const DIST_SUB: u32 = 1 << 15;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const PRECODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const STEP16: [usize; 16] = [
    0, 16, 16, 18, 16, 20, 18, 21, 16, 18, 20, 22, 24, 26, 28, 30,
];

const SLACK: usize = 32;
const FAST_OUT_MARGIN: usize = 288;

struct FixedTables {
    litlen: [u32; 512],
    dist: [u32; 32],
}

fn fixed_tables() -> &'static FixedTables {
    static FIXED: OnceLock<FixedTables> = OnceLock::new();
    FIXED.get_or_init(|| {
        let mut ll_lens = [0u8; 288];
        ll_lens[..144].fill(8);
        ll_lens[144..256].fill(9);
        ll_lens[256..280].fill(7);
        ll_lens[280..288].fill(8);
        let d_lens = [5u8; 32];
        let mut ll_buf = [MaybeUninit::<u32>::uninit(); LITLEN_TABLE_CAP];
        let mut d_buf = [MaybeUninit::<u32>::uninit(); DIST_TABLE_CAP];
        let (ll_root, ll_used) = build_litlen_table(&ll_lens, &mut ll_buf).expect("fixed litlen");
        let (d_root, d_used) = build_dist_table(&d_lens, &mut d_buf).expect("fixed dist");
        debug_assert_eq!((ll_root, ll_used), (9, 512));
        debug_assert_eq!((d_root, d_used), (5, 32));
        let mut litlen = [0u32; 512];
        let mut dist = [0u32; 32];
        // SAFETY: `build_litlen_table` / `build_dist_table` 已初始化全部 `512` / `32` 项。
        unsafe {
            std::ptr::copy_nonoverlapping(ll_buf.as_ptr() as *const u32, litlen.as_mut_ptr(), 512);
            std::ptr::copy_nonoverlapping(d_buf.as_ptr() as *const u32, dist.as_mut_ptr(), 32);
        }
        FixedTables { litlen, dist }
    })
}

/// 解析 PDF `FlateDecode`（zlib 头优先；一个字节都解不出时跳过 2 字节按裸 deflate 重试）。
pub(crate) fn inflate_pdf(
    input: &[u8],
    limit: usize,
    early_stop: bool,
) -> Result<Vec<u8>, InflateError> {
    if input.is_empty() || (early_stop && limit == 0) {
        return Ok(Vec::new());
    }
    if let Some(off) = parse_zlib_header(input) {
        let out = inflate_raw_tolerant(&input[off..], limit, early_stop)?;
        if !out.is_empty() || input.len() <= 2 {
            return Ok(out);
        }
    }
    if input.len() > 2 {
        return inflate_raw_tolerant(&input[2..], limit, early_stop);
    }
    Ok(Vec::new())
}

/// 检查 RFC 1950 zlib 头部并返回 deflate 载荷起始偏移。
#[inline]
fn parse_zlib_header(input: &[u8]) -> Option<usize> {
    if input.len() < 2 {
        return None;
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return None;
    }
    if !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31) {
        return None;
    }
    let fdict = (flg & 0x20) != 0;
    let off = if fdict { 6 } else { 2 };
    (off <= input.len()).then_some(off)
}

/// 容错裸 RFC 1951 Inflate：损坏/截断时保留已解出的字节；`!early_stop` 超限返回 `TooLarge`。
pub(crate) fn inflate_raw_tolerant(
    input: &[u8],
    limit: usize,
    early_stop: bool,
) -> Result<Vec<u8>, InflateError> {
    if input.is_empty() || (early_stop && limit == 0) {
        return Ok(Vec::new());
    }
    let init_min = if early_stop { 512 } else { 1024 };
    let init_cap = input
        .len()
        .saturating_mul(3)
        .max(init_min)
        .min(limit.saturating_add(SLACK))
        .min(8 << 20);
    let mut out = Vec::with_capacity(init_cap);
    match inflate_into(input, &mut out, limit, early_stop) {
        Ok(()) | Err(StepStop::CorruptOrTruncated) => {
            if early_stop && out.len() > limit {
                out.truncate(limit);
            }
            Ok(out)
        }
        Err(StepStop::EarlyDone) => {
            out.truncate(limit);
            Ok(out)
        }
        Err(StepStop::TooLarge) => Err(InflateError::TooLarge),
    }
}

enum StepStop {
    TooLarge,
    EarlyDone,
    CorruptOrTruncated,
}

struct BitReader<'a> {
    input: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.input.len() {
            self.buf |= u64::from(self.input[self.pos]) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
    fn take(&mut self, n: u32) -> Result<u32, StepStop> {
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(StepStop::CorruptOrTruncated);
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    #[inline]
    fn rewind_bytes(&mut self) {
        debug_assert!(self.bits.is_multiple_of(8));
        let back = (self.bits / 8) as usize;
        self.pos -= back;
        self.buf = 0;
        self.bits = 0;
    }
}

#[inline(always)]
fn bit_reverse_15(mut x: u32, len: u32) -> usize {
    x = ((x & 0x5555) << 1) | ((x >> 1) & 0x5555);
    x = ((x & 0x3333) << 2) | ((x >> 2) & 0x3333);
    x = ((x & 0x0F0F) << 4) | ((x >> 4) & 0x0F0F);
    x = ((x & 0x00FF) << 8) | ((x >> 8) & 0x00FF);
    (x >> (16 - len)) as usize
}

fn build_litlen_table(
    lens: &[u8],
    table: &mut [MaybeUninit<u32>; LITLEN_TABLE_CAP],
) -> Option<(u32, usize)> {
    let mut bl_count = [0u16; 16];
    let mut max_len = 0usize;
    let mut total_syms = 0usize;
    for &l in lens {
        if l > 15 {
            return None;
        }
        if l != 0 {
            bl_count[l as usize] += 1;
            total_syms += 1;
            if l as usize > max_len {
                max_len = l as usize;
            }
        }
    }
    if max_len == 0 {
        return None;
    }
    let mut left = 1i32;
    for &cnt in &bl_count[1..=max_len] {
        left = (left << 1) - i32::from(cnt);
        if left < 0 {
            return None;
        }
    }
    if left > 0 && !(total_syms == 1 && max_len == 1) {
        return None;
    }

    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for b in 1..=max_len {
        code = (code + u32::from(bl_count[b - 1])) << 1;
        next_code[b] = code;
    }

    let root_bits = (max_len as u32).min(LITLEN_BITS);
    let root_size = 1usize << root_bits;
    if left > 0 {
        for slot in &mut table[..root_size] {
            slot.write(0);
        }
    }

    if max_len <= LITLEN_BITS as usize {
        for (sym, &len) in lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = u32::from(len);
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = bit_reverse_15(c, l);
            let entry = make_litlen_entry(sym, len);
            let step = 1usize << l;
            let mut idx = rev;
            while idx < root_size {
                table[idx].write(entry);
                idx += step;
            }
        }
        return Some((root_bits, root_size));
    }

    let root_mask = root_size - 1;
    let mut sub_max = [0u8; 1 << LITLEN_BITS];
    let mut syms_rev = [(0u16, 0u16, 0u8); 288];
    let mut long_count = 0usize;

    for (sym, &len) in lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let l = u32::from(len);
        let c = next_code[len as usize];
        next_code[len as usize] += 1;
        let rev = bit_reverse_15(c, l);
        if l <= LITLEN_BITS {
            let entry = make_litlen_entry(sym, len);
            let step = 1usize << l;
            let mut idx = rev;
            while idx < root_size {
                table[idx].write(entry);
                idx += step;
            }
        } else {
            let pfx = rev & root_mask;
            let sub_b = len - LITLEN_BITS as u8;
            if sub_b > sub_max[pfx] {
                sub_max[pfx] = sub_b;
            }
            syms_rev[long_count] = (sym as u16, rev as u16, len);
            long_count += 1;
        }
    }

    let mut sub_off = root_size;
    for (pfx, &sb) in sub_max.iter().enumerate() {
        if sb == 0 {
            continue;
        }
        let sz = 1usize << sb;
        if sub_off + sz > LITLEN_TABLE_CAP {
            return None;
        }
        for slot in &mut table[sub_off..sub_off + sz] {
            slot.write(0);
        }
        table[pfx].write(LL_SUB | ((sub_off as u32) << 16) | (u32::from(sb) << 8) | LITLEN_BITS);
        sub_off += sz;
    }
    for &(sym, rev, len) in &syms_rev[..long_count] {
        let pfx = (rev as usize) & root_mask;
        // SAFETY: `pfx` 对应 `sub_max[pfx] > 0`，刚写入有效 `LL_SUB` 表项。
        let sub_entry = unsafe { table[pfx].assume_init() };
        let base_off = ((sub_entry >> 16) & 0x0FFF) as usize;
        let sub_bits = (sub_entry >> 8) & 0xFF;
        let sub_sz = 1usize << sub_bits;
        let rem_len = len - LITLEN_BITS as u8;
        let entry = make_litlen_entry(sym as usize, rem_len);
        let step = 1usize << rem_len;
        let mut idx = (rev as usize) >> LITLEN_BITS;
        while idx < sub_sz {
            table[base_off + idx].write(entry);
            idx += step;
        }
    }
    Some((root_bits, sub_off))
}

#[inline(always)]
fn make_litlen_entry(sym: usize, bits: u8) -> u32 {
    if sym < 256 {
        LL_LIT | ((sym as u32) << 16) | u32::from(bits)
    } else if sym == 256 {
        LL_EOB | u32::from(bits)
    } else if sym <= 285 {
        let idx = sym - 257;
        LL_LEN
            | (u32::from(LEN_BASE[idx]) << 16)
            | (u32::from(LEN_EXTRA[idx]) << 8)
            | u32::from(bits)
    } else {
        0
    }
}

fn build_dist_table(
    lens: &[u8],
    table: &mut [MaybeUninit<u32>; DIST_TABLE_CAP],
) -> Option<(u32, usize)> {
    let mut bl_count = [0u16; 16];
    let mut max_len = 0usize;
    let mut total_syms = 0usize;
    for &l in lens {
        if l > 15 {
            return None;
        }
        if l != 0 {
            bl_count[l as usize] += 1;
            total_syms += 1;
            if l as usize > max_len {
                max_len = l as usize;
            }
        }
    }
    if max_len == 0 {
        table[0].write(0);
        table[1].write(0);
        return Some((1, 2));
    }
    let mut left = 1i32;
    for &cnt in &bl_count[1..=max_len] {
        left = (left << 1) - i32::from(cnt);
        if left < 0 {
            return None;
        }
    }
    if left > 0 && !(total_syms == 1 && max_len == 1) {
        return None;
    }

    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for b in 1..=max_len {
        code = (code + u32::from(bl_count[b - 1])) << 1;
        next_code[b] = code;
    }

    let root_bits = (max_len as u32).min(DIST_BITS);
    let root_size = 1usize << root_bits;
    if left > 0 {
        for slot in &mut table[..root_size] {
            slot.write(0);
        }
    }

    if max_len <= DIST_BITS as usize {
        for (sym, &len) in lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = u32::from(len);
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = bit_reverse_15(c, l);
            let entry = make_dist_entry(sym, len);
            let step = 1usize << l;
            let mut idx = rev;
            while idx < root_size {
                table[idx].write(entry);
                idx += step;
            }
        }
        return Some((root_bits, root_size));
    }

    let root_mask = root_size - 1;
    let mut sub_max = [0u8; 1 << DIST_BITS];
    let mut syms_rev = [(0u8, 0u16, 0u8); 32];
    let mut long_count = 0usize;

    for (sym, &len) in lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let l = u32::from(len);
        let c = next_code[len as usize];
        next_code[len as usize] += 1;
        let rev = bit_reverse_15(c, l);
        if l <= DIST_BITS {
            let entry = make_dist_entry(sym, len);
            let step = 1usize << l;
            let mut idx = rev;
            while idx < root_size {
                table[idx].write(entry);
                idx += step;
            }
        } else {
            let pfx = rev & root_mask;
            let sub_b = len - DIST_BITS as u8;
            if sub_b > sub_max[pfx] {
                sub_max[pfx] = sub_b;
            }
            syms_rev[long_count] = (sym as u8, rev as u16, len);
            long_count += 1;
        }
    }

    let mut sub_off = root_size;
    for (pfx, &sb) in sub_max.iter().enumerate() {
        if sb == 0 {
            continue;
        }
        let sz = 1usize << sb;
        if sub_off + sz > DIST_TABLE_CAP {
            return None;
        }
        for slot in &mut table[sub_off..sub_off + sz] {
            slot.write(0);
        }
        table[pfx].write(DIST_SUB | ((sub_off as u32) << 16) | (u32::from(sb) << 8) | DIST_BITS);
        sub_off += sz;
    }
    for &(sym, rev, len) in &syms_rev[..long_count] {
        let pfx = (rev as usize) & root_mask;
        // SAFETY: `pfx` 对应 `sub_max[pfx] > 0`，刚写入有效 `DIST_SUB` 表项。
        let sub_entry = unsafe { table[pfx].assume_init() };
        let base_off = (sub_entry >> 16) as usize;
        let sub_bits = (sub_entry >> 8) & 0x7F;
        let sub_sz = 1usize << sub_bits;
        let rem_len = len - DIST_BITS as u8;
        let entry = make_dist_entry(sym as usize, rem_len);
        let step = 1usize << rem_len;
        let mut idx = (rev as usize) >> DIST_BITS;
        while idx < sub_sz {
            table[base_off + idx].write(entry);
            idx += step;
        }
    }
    Some((root_bits, sub_off))
}

#[inline(always)]
fn make_dist_entry(sym: usize, bits: u8) -> u32 {
    if sym < 30 {
        (u32::from(DIST_BASE[sym]) << 16) | (u32::from(DIST_EXTRA[sym]) << 8) | u32::from(bits)
    } else {
        0
    }
}

fn build_precode_table(lens: &[u8; 19], table: &mut [u16; 128]) -> bool {
    let mut bl_count = [0u16; 8];
    let mut max_len = 0usize;
    for &l in lens {
        if l > 7 {
            return false;
        }
        if l != 0 {
            bl_count[l as usize] += 1;
            if l as usize > max_len {
                max_len = l as usize;
            }
        }
    }
    if max_len == 0 {
        return false;
    }
    let mut left = 1i32;
    for &cnt in &bl_count[1..=max_len] {
        left = (left << 1) - i32::from(cnt);
        if left < 0 {
            return false;
        }
    }
    if left > 0 {
        return false;
    }

    let mut next_code = [0u32; 8];
    let mut code = 0u32;
    for b in 1..=7 {
        code = (code + u32::from(bl_count[b - 1])) << 1;
        next_code[b] = code;
    }

    table.fill(0);
    for (sym, &len) in lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let l = u32::from(len);
        let c = next_code[len as usize];
        next_code[len as usize] += 1;
        let rev = bit_reverse_15(c, l);
        let entry = ((sym as u16) << 8) | u16::from(len);
        let step = 1usize << l;
        let mut idx = rev;
        while idx < 128 {
            table[idx] = entry;
            idx += step;
        }
    }
    true
}

#[inline(always)]
unsafe fn copy_match_fast(dst: *mut u8, dist: usize, len: usize) {
    if dist == 1 {
        // SAFETY: `dist == 1 <= cur_len` 且 `dst` 有 `len + SLACK` 可写空间。
        let byte = unsafe { *dst.sub(1) };
        unsafe { std::ptr::write_bytes(dst, byte, len) };
        return;
    }
    if dist >= 16 {
        // SAFETY: `dist >= 16` 保证每次 16 B 拷贝源与目标不重叠，尾超写不超过 15 B < SLACK。
        let src = unsafe { dst.sub(dist) };
        unsafe {
            let v = (src as *const u128).read_unaligned();
            (dst as *mut u128).write_unaligned(v);
        }
        if len <= 16 {
            return;
        }
        let mut s = unsafe { src.add(16) };
        let mut d = unsafe { dst.add(16) };
        let end = unsafe { dst.add(len) };
        while d < end {
            unsafe {
                let v = (s as *const u128).read_unaligned();
                (d as *mut u128).write_unaligned(v);
                s = s.add(16);
                d = d.add(16);
            }
        }
        return;
    }
    if len <= 8 && dist >= 8 {
        // SAFETY: `dist >= 8` 不重叠，`len + SLACK >= 32`。
        unsafe {
            let v = (dst.sub(dist) as *const u64).read_unaligned();
            (dst as *mut u64).write_unaligned(v);
        }
        return;
    }
    if len <= 4 && dist >= 4 {
        // SAFETY: `dist >= 4` 不重叠，`len + SLACK >= 32`。
        unsafe {
            let v = (dst.sub(dist) as *const u32).read_unaligned();
            (dst as *mut u32).write_unaligned(v);
        }
        return;
    }
    if len <= 16 {
        // SAFETY: 逐字节拷贝正确处理所有重叠距离。
        unsafe {
            let mut src = dst.sub(dist);
            let mut d = dst;
            let end = dst.add(len);
            while d < end {
                *d = *src;
                src = src.add(1);
                d = d.add(1);
            }
        }
        return;
    }
    let step = STEP16[dist];
    // SAFETY: `step <= 30 <= len + SLACK`，先生成 `step` 周期种子，再以 `step >= 16` 无重叠 16 B 拷贝。
    unsafe {
        let mut s = dst.sub(dist);
        let mut d = dst;
        let seed_end = dst.add(step);
        while d < seed_end {
            *d = *s;
            s = s.add(1);
            d = d.add(1);
        }
        let end = dst.add(len);
        let mut src = dst;
        while d < end {
            let v = (src as *const u128).read_unaligned();
            (d as *mut u128).write_unaligned(v);
            src = src.add(16);
            d = d.add(16);
        }
    }
}

#[inline]
unsafe fn copy_match_exact(dst: *mut u8, dist: usize, len: usize) {
    if dist == 1 {
        // SAFETY: `dist == 1 <= cur_len` 且 `[dst..dst+len)` 已预留。
        let byte = unsafe { *dst.sub(1) };
        unsafe { std::ptr::write_bytes(dst, byte, len) };
    } else if dist >= len {
        // SAFETY: 无重叠且目标长度精确为 `len`。
        unsafe { std::ptr::copy_nonoverlapping(dst.sub(dist), dst, len) };
    } else {
        // SAFETY: 重叠逐字节复制，不超写。
        unsafe {
            let mut src = dst.sub(dist);
            let mut d = dst;
            let end = dst.add(len);
            while d < end {
                *d = *src;
                src = src.add(1);
                d = d.add(1);
            }
        }
    }
}

fn inflate_into(
    input: &[u8],
    out: &mut Vec<u8>,
    max_out: usize,
    early_stop: bool,
) -> Result<(), StepStop> {
    let mut br = BitReader::new(input);
    let mut dyn_litlen = [MaybeUninit::<u32>::uninit(); LITLEN_TABLE_CAP];
    let mut dyn_dist = [MaybeUninit::<u32>::uninit(); DIST_TABLE_CAP];

    loop {
        let bfinal = br.take(1)?;
        let btype = br.take(2)?;
        match btype {
            0 => {
                br.align_byte();
                br.rewind_bytes();
                let hdr = input
                    .get(br.pos..br.pos + 4)
                    .ok_or(StepStop::CorruptOrTruncated)?;
                br.pos += 4;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err(StepStop::CorruptOrTruncated);
                }
                let n = usize::from(len);
                let avail = input.len().saturating_sub(br.pos);
                let take = n.min(avail);
                if early_stop {
                    let need = max_out.saturating_sub(out.len());
                    let copy_n = take.min(need);
                    out.extend_from_slice(&input[br.pos..br.pos + copy_n]);
                    br.pos += copy_n;
                    if out.len() >= max_out {
                        return Err(StepStop::EarlyDone);
                    }
                    if take < n {
                        return Err(StepStop::CorruptOrTruncated);
                    }
                } else {
                    if out.len().saturating_add(take) > max_out {
                        return Err(StepStop::TooLarge);
                    }
                    out.extend_from_slice(&input[br.pos..br.pos + take]);
                    br.pos += take;
                    if take < n {
                        return Err(StepStop::CorruptOrTruncated);
                    }
                }
            }
            1 => {
                let ft = fixed_tables();
                decode_huffman_block(
                    &mut br, &ft.litlen, 9, &ft.dist, 5, out, max_out, early_stop,
                )?;
            }
            2 => {
                let hlit = br.take(5)? as usize + 257;
                let hdist = br.take(5)? as usize + 1;
                let hclen = br.take(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(StepStop::CorruptOrTruncated);
                }
                let mut pre_lens = [0u8; 19];
                for &slot in &PRECODE_ORDER[..hclen] {
                    pre_lens[slot] = br.take(3)? as u8;
                }
                let mut pre_table = [0u16; 128];
                if !build_precode_table(&pre_lens, &mut pre_table) {
                    return Err(StepStop::CorruptOrTruncated);
                }
                let total = hlit + hdist;
                let mut code_lens = [0u8; 320];
                let mut idx = 0usize;
                while idx < total {
                    if br.bits < 7 {
                        br.refill();
                    }
                    let entry = pre_table[(br.buf & 0x7F) as usize];
                    let blen = u32::from(entry & 0xFF);
                    if blen == 0 || br.bits < blen {
                        return Err(StepStop::CorruptOrTruncated);
                    }
                    br.buf >>= blen;
                    br.bits -= blen;
                    let sym = (entry >> 8) as u8;
                    if sym < 16 {
                        code_lens[idx] = sym;
                        idx += 1;
                    } else if sym == 16 {
                        if idx == 0 {
                            return Err(StepStop::CorruptOrTruncated);
                        }
                        let rep = br.take(2)? as usize + 3;
                        if idx + rep > total {
                            return Err(StepStop::CorruptOrTruncated);
                        }
                        let prev = code_lens[idx - 1];
                        code_lens[idx..idx + rep].fill(prev);
                        idx += rep;
                    } else if sym == 17 {
                        let rep = br.take(3)? as usize + 3;
                        if idx + rep > total {
                            return Err(StepStop::CorruptOrTruncated);
                        }
                        code_lens[idx..idx + rep].fill(0);
                        idx += rep;
                    } else {
                        let rep = br.take(7)? as usize + 11;
                        if idx + rep > total {
                            return Err(StepStop::CorruptOrTruncated);
                        }
                        code_lens[idx..idx + rep].fill(0);
                        idx += rep;
                    }
                }
                if code_lens[256] == 0 {
                    return Err(StepStop::CorruptOrTruncated);
                }
                let Some((ll_root, ll_used)) =
                    build_litlen_table(&code_lens[..hlit], &mut dyn_litlen)
                else {
                    return Err(StepStop::CorruptOrTruncated);
                };
                let Some((d_root, d_used)) =
                    build_dist_table(&code_lens[hlit..total], &mut dyn_dist)
                else {
                    return Err(StepStop::CorruptOrTruncated);
                };
                // SAFETY: `build_litlen_table` / `build_dist_table` 已初始化前 `ll_used` / `d_used` 个槽位。
                let ll_slice = unsafe {
                    std::slice::from_raw_parts(dyn_litlen.as_ptr() as *const u32, ll_used)
                };
                let d_slice =
                    unsafe { std::slice::from_raw_parts(dyn_dist.as_ptr() as *const u32, d_used) };
                decode_huffman_block(
                    &mut br, ll_slice, ll_root, d_slice, d_root, out, max_out, early_stop,
                )?;
            }
            _ => return Err(StepStop::CorruptOrTruncated),
        }
        if bfinal != 0 {
            return Ok(());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_huffman_block(
    br: &mut BitReader<'_>,
    ll_table: &[u32],
    ll_root_bits: u32,
    d_table: &[u32],
    d_root_bits: u32,
    out: &mut Vec<u8>,
    max_out: usize,
    early_stop: bool,
) -> Result<(), StepStop> {
    let ll_mask = (1usize << ll_root_bits) - 1;
    let d_mask = (1usize << d_root_bits) - 1;
    let input = br.input;
    let in_base = input.as_ptr();
    let in_len = input.len();

    loop {
        let consumed_bytes = (br.bits / 8) as usize;
        let rem_bits = br.bits & 7;
        let mut in_pos = br.pos - consumed_bytes;
        let mut bit_off: u32 = if rem_bits == 0 {
            0
        } else {
            in_pos -= 1;
            8 - rem_bits
        };

        let fast_needed = FAST_OUT_MARGIN + SLACK;
        if out.len() + FAST_OUT_MARGIN <= max_out && out.capacity() - out.len() < fast_needed {
            let cap_budget = max_out.saturating_add(SLACK).saturating_sub(out.len());
            let want = out
                .len()
                .max(4096)
                .saturating_add(SLACK)
                .max(fast_needed)
                .min(cap_budget);
            out.reserve_exact(want);
        }

        let out_fast_limit = out
            .capacity()
            .saturating_sub(FAST_OUT_MARGIN + SLACK)
            .min(max_out.saturating_sub(FAST_OUT_MARGIN));

        if in_pos + 16 > in_len || out.len() >= out_fast_limit {
            break;
        }

        let in_fast_end = in_len - 16;
        let out_base = out.as_mut_ptr();
        let mut out_len = out.len();
        let mut hit_eob = false;
        let mut corrupt = false;

        // SAFETY:
        // - `in_pos <= in_fast_end = in_len - 16`，每次 64-bit 非对齐读取严格在 `input` 内；
        // - `out_len < out_fast_limit <= out.capacity() - (FAST_OUT_MARGIN + SLACK)`，
        //   单轮最多写 3 个字面量或 1 次 258 B 匹配 + 32 B wildcopy 余量，绝不越界；
        // - 循环结束后立即 `out.set_len(out_len)` 写回精确长度。
        unsafe {
            while in_pos <= in_fast_end && out_len < out_fast_limit {
                let mut bitbuf =
                    (in_base.add(in_pos) as *const u64).read_unaligned().to_le() >> bit_off;
                let mut entry = *ll_table.get_unchecked((bitbuf as usize) & ll_mask);

                if (entry as i32) < 0 {
                    let b1 = entry & 0xFF;
                    *out_base.add(out_len) = (entry >> 16) as u8;
                    out_len += 1;
                    bitbuf >>= b1;
                    bit_off += b1;

                    entry = *ll_table.get_unchecked((bitbuf as usize) & ll_mask);
                    if (entry as i32) < 0 {
                        let b2 = entry & 0xFF;
                        *out_base.add(out_len) = (entry >> 16) as u8;
                        out_len += 1;
                        bitbuf >>= b2;
                        bit_off += b2;

                        entry = *ll_table.get_unchecked((bitbuf as usize) & ll_mask);
                        if (entry as i32) < 0 {
                            let b3 = entry & 0xFF;
                            *out_base.add(out_len) = (entry >> 16) as u8;
                            out_len += 1;
                            bit_off += b3;
                            in_pos += (bit_off >> 3) as usize;
                            bit_off &= 7;
                            continue;
                        }
                    }
                }

                if (entry & LL_SUB) != 0 {
                    bitbuf >>= LITLEN_BITS;
                    bit_off += LITLEN_BITS;
                    let sub_off = ((entry >> 16) & 0x0FFF) as usize;
                    let sub_mask = (1usize << ((entry >> 8) & 0xFF)) - 1;
                    entry = *ll_table.get_unchecked(sub_off + ((bitbuf as usize) & sub_mask));
                    if (entry as i32) < 0 {
                        let bl = entry & 0xFF;
                        *out_base.add(out_len) = (entry >> 16) as u8;
                        out_len += 1;
                        bit_off += bl;
                        in_pos += (bit_off >> 3) as usize;
                        bit_off &= 7;
                        continue;
                    }
                }

                let bl = entry & 0xFF;
                if bl == 0 {
                    corrupt = true;
                    break;
                }
                if (entry & LL_EOB) != 0 {
                    bit_off += bl;
                    in_pos += (bit_off >> 3) as usize;
                    bit_off &= 7;
                    hit_eob = true;
                    break;
                }

                let extra_l = (entry >> 8) & 0xFF;
                bitbuf >>= bl;
                let match_len = ((entry >> 16) & 0x0FFF) as usize
                    + ((bitbuf & ((1u64 << extra_l) - 1)) as usize);
                bitbuf >>= extra_l;
                bit_off += bl + extra_l;

                if bit_off > 36 {
                    in_pos += (bit_off >> 3) as usize;
                    bit_off &= 7;
                    bitbuf =
                        (in_base.add(in_pos) as *const u64).read_unaligned().to_le() >> bit_off;
                }

                let mut d_entry = *d_table.get_unchecked((bitbuf as usize) & d_mask);
                if (d_entry & DIST_SUB) != 0 {
                    bitbuf >>= DIST_BITS;
                    bit_off += DIST_BITS;
                    let sub_off = (d_entry >> 16) as usize;
                    let sub_mask = (1usize << ((d_entry >> 8) & 0x7F)) - 1;
                    d_entry = *d_table.get_unchecked(sub_off + ((bitbuf as usize) & sub_mask));
                }
                let dbl = d_entry & 0xFF;
                if dbl == 0 {
                    corrupt = true;
                    break;
                }
                let extra_d = (d_entry >> 8) & 0x7F;
                bitbuf >>= dbl;
                let dist = (d_entry >> 16) as usize + ((bitbuf & ((1u64 << extra_d) - 1)) as usize);
                bit_off += dbl + extra_d;
                in_pos += (bit_off >> 3) as usize;
                bit_off &= 7;

                if dist > out_len {
                    corrupt = true;
                    break;
                }
                copy_match_fast(out_base.add(out_len), dist, match_len);
                out_len += match_len;
            }
            out.set_len(out_len);
        }

        if corrupt {
            return Err(StepStop::CorruptOrTruncated);
        }

        if bit_off == 0 {
            br.pos = in_pos;
            br.buf = 0;
            br.bits = 0;
        } else {
            br.pos = in_pos + 1;
            br.buf = u64::from(input[in_pos]) >> bit_off;
            br.bits = 8 - bit_off;
        }

        if hit_eob {
            return Ok(());
        }
    }

    // 精确安全慢速回路：处理末尾 < 16 B 或临近 `max_out`
    loop {
        if br.bits < 15 {
            br.refill();
        }
        let mut entry = ll_table[(br.buf as usize) & ll_mask];
        if (entry & LL_SUB) != 0 {
            if br.bits < LITLEN_BITS {
                return Err(StepStop::CorruptOrTruncated);
            }
            br.buf >>= LITLEN_BITS;
            br.bits -= LITLEN_BITS;
            let sub_off = ((entry >> 16) & 0x0FFF) as usize;
            let sub_mask = (1usize << ((entry >> 8) & 0xFF)) - 1;
            entry = ll_table[sub_off + ((br.buf as usize) & sub_mask)];
        }
        let bl = entry & 0xFF;
        if bl == 0 || br.bits < bl {
            return Err(StepStop::CorruptOrTruncated);
        }
        br.buf >>= bl;
        br.bits -= bl;

        if (entry as i32) < 0 {
            if out.len() >= max_out {
                return Err(if early_stop {
                    StepStop::EarlyDone
                } else {
                    StepStop::TooLarge
                });
            }
            out.push((entry >> 16) as u8);
            if early_stop && out.len() >= max_out {
                return Err(StepStop::EarlyDone);
            }
            continue;
        }
        if (entry & LL_EOB) != 0 {
            return Ok(());
        }

        let extra_l = (entry >> 8) & 0xFF;
        let add_l = if extra_l > 0 {
            br.take(extra_l)? as usize
        } else {
            0
        };
        let match_len = ((entry >> 16) & 0x0FFF) as usize + add_l;

        if br.bits < 15 {
            br.refill();
        }
        let mut d_entry = d_table[(br.buf as usize) & d_mask];
        if (d_entry & DIST_SUB) != 0 {
            if br.bits < DIST_BITS {
                return Err(StepStop::CorruptOrTruncated);
            }
            br.buf >>= DIST_BITS;
            br.bits -= DIST_BITS;
            let sub_off = (d_entry >> 16) as usize;
            let sub_mask = (1usize << ((d_entry >> 8) & 0x7F)) - 1;
            d_entry = d_table[sub_off + ((br.buf as usize) & sub_mask)];
        }
        let dbl = d_entry & 0xFF;
        if dbl == 0 || br.bits < dbl {
            return Err(StepStop::CorruptOrTruncated);
        }
        br.buf >>= dbl;
        br.bits -= dbl;
        let extra_d = (d_entry >> 8) & 0x7F;
        let add_d = if extra_d > 0 {
            br.take(extra_d)? as usize
        } else {
            0
        };
        let dist = (d_entry >> 16) as usize + add_d;

        if dist == 0 || dist > out.len() {
            return Err(StepStop::CorruptOrTruncated);
        }
        if out.len().saturating_add(match_len) > max_out {
            if early_stop {
                let take = max_out.saturating_sub(out.len());
                if take > 0 {
                    let cur = out.len();
                    out.reserve_exact(take);
                    // SAFETY: 已预留 `take` 字节，`dist <= cur`。
                    unsafe {
                        copy_match_exact(out.as_mut_ptr().add(cur), dist, take);
                        out.set_len(cur + take);
                    }
                }
                return Err(StepStop::EarlyDone);
            }
            return Err(StepStop::TooLarge);
        }
        let cur = out.len();
        out.reserve(match_len);
        // SAFETY: 已预留 `match_len` 字节，`dist <= cur`，`copy_match_exact` 不超写。
        unsafe {
            copy_match_exact(out.as_mut_ptr().add(cur), dist, match_len);
            out.set_len(cur + match_len);
        }
        if early_stop && out.len() >= max_out {
            return Err(StepStop::EarlyDone);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflate_pdf_matches_miniz_oxide_and_prefix_and_limits() {
        let samples: Vec<Vec<u8>> = vec![
            vec![],
            b"hello world".to_vec(),
            vec![b'x'; 50_000],
            b"abcde".repeat(10_000),
            (0..=255u8).cycle().take(65_536).collect(),
        ];
        for (i, plain) in samples.iter().enumerate() {
            for level in [0u8, 1, 6, 9] {
                let z = miniz_oxide::deflate::compress_to_vec_zlib(plain, level);
                let got = inflate_pdf(&z, plain.len() + 16, false).unwrap();
                assert_eq!(got, *plain, "sample {i} level {level}");
                let exact = inflate_pdf(&z, plain.len(), false).unwrap();
                assert_eq!(exact, *plain);
                if !plain.is_empty() {
                    assert_eq!(
                        inflate_pdf(&z, plain.len() - 1, false),
                        Err(InflateError::TooLarge)
                    );
                    let pref = inflate_pdf(&z, plain.len().min(64), true).unwrap();
                    assert_eq!(pref, plain[..plain.len().min(64)]);
                }
            }
        }
    }
}
