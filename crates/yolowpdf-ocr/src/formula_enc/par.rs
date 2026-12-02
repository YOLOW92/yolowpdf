//! 并行映射与按块并行修改：直接复用 `yolowpdf_infer::par` 常驻线程池，消除每算子线程创建开销。

/// 对 `0..n` 各自算 `f(i)`，按原序返回结果。
pub(crate) fn map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    if n == 0 {
        return Vec::new();
    }
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let ptr = slots.as_mut_ptr() as usize;
    yolowpdf_infer::par::parallel_for(n, |i| {
        let r = f(i);
        // SAFETY: 每个 `i` 唯一对应 `slots[i]`，且在 `parallel_for` 返回前 `slots` 不会被移动或释放。
        unsafe { *(ptr as *mut Option<R>).add(i) = Some(r) };
    });
    slots
        .into_iter()
        .map(|s| s.expect("parallel_for 覆盖所有槽"))
        .collect()
}

/// 把 `slice` 按 `chunk` 切块，每块 `(下标, &mut [T])` 并行执行 `f`。
pub(crate) fn chunks_mut<T: Send>(
    slice: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    yolowpdf_infer::par::parallel_chunks_mut(slice, chunk, f);
}
