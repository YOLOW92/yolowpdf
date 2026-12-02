//! 矩阵乘的微内核：把打包好的 A 条（kc×MR）与 B 条（kc×NR）相乘，加到 C 的 MR×NR 块上。
//! x86_64 上运行时检测到 AVX2 + FMA 就用 4× 展开 + 软件预取的手写微内核，否则走通用内核。

use std::sync::OnceLock;

/// [推导] 微内核的行数、列数：AVX2 有 16 个 ymm 寄存器，6×16 的 C 块用 12 个做累加器
/// （每行 2 个 8 宽向量），再加 2 个装 B 的一行、1 个广播 A，共 15 个，不溢出到栈。
pub(crate) const MR: usize = 6;
pub(crate) const NR: usize = 16;

/// 微内核：`(kc, a, b, c, ldc, mr, nr)`，`a` 是打包好的 kc×MR、`b` 是打包好的 kc×NR，
/// 把乘积加到 C 左上 mr×nr 的位置。
pub(crate) type Kernel = unsafe fn(usize, *const f32, *const f32, *mut f32, usize, usize, usize);

/// 本机可用的最快内核（只检测一次）。
pub(crate) fn best() -> Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    *K.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return avx2::kernel as Kernel;
        }
        generic as Kernel
    })
}

/// 本机能跑的全部内核（测试逐一对照用）。
#[cfg(test)]
pub(crate) fn all() -> Vec<Kernel> {
    #[allow(unused_mut)]
    let mut v: Vec<Kernel> = vec![generic];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        v.push(avx2::kernel);
    }
    v
}

/// 通用内核：固定大小的累加数组，内层是对连续 NR 个数的乘加，编译器能自动向量化。
///
/// # Safety
/// 见 [`Kernel`] 的调用约定。
unsafe fn generic(
    kc: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    mr: usize,
    nr: usize,
) {
    // SAFETY: 长度由调用约定保证
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts(a, kc * MR),
            std::slice::from_raw_parts(b, kc * NR),
        )
    };
    let mut acc = [[0f32; NR]; MR];
    for (ap, bp) in a.as_chunks::<MR>().0.iter().zip(b.as_chunks::<NR>().0) {
        for (row, &av) in acc.iter_mut().zip(ap) {
            for (s, &bv) in row.iter_mut().zip(bp) {
                *s += av * bv;
            }
        }
    }
    for (i, row) in acc.iter().enumerate().take(mr) {
        for (j, &v) in row.iter().enumerate().take(nr) {
            // SAFETY: i < mr、j < nr，在调用约定保证的范围里
            unsafe { *c.add(i * ldc + j) += v };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{MR, NR};
    use std::arch::x86_64::*;

    /// AVX2 + FMA 的 6×16 内核（4× K-循环展开 + 预取）。
    ///
    /// # Safety
    /// 见 [`super::Kernel`] 的调用约定；另需 CPU 支持 avx2、fma（由 [`super::best`] 检测）。
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn kernel(
        kc: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        mr: usize,
        nr: usize,
    ) {
        const V: usize = 8;
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c40 = _mm256_setzero_ps();
        let mut c41 = _mm256_setzero_ps();
        let mut c50 = _mm256_setzero_ps();
        let mut c51 = _mm256_setzero_ps();

        let (mut a, mut b) = (a, b);
        macro_rules! step {
            () => {
                let b0 = _mm256_loadu_ps(b);
                let b1 = _mm256_loadu_ps(b.add(V));
                let a0 = _mm256_broadcast_ss(&*a);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_broadcast_ss(&*a.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_broadcast_ss(&*a.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_broadcast_ss(&*a.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                let a4 = _mm256_broadcast_ss(&*a.add(4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);
                let a5 = _mm256_broadcast_ss(&*a.add(5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);
                a = a.add(MR);
                b = b.add(NR);
            };
        }

        // SAFETY: 读写范围见调用约定；4× 展开配精确余数循环，无越界读。
        unsafe {
            let mut rem = kc;
            while rem >= 4 {
                _mm_prefetch(b.add(8 * NR) as *const i8, _MM_HINT_T0);
                step!();
                step!();
                step!();
                step!();
                rem -= 4;
            }
            while rem > 0 {
                step!();
                rem -= 1;
            }
            let acc = [c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51];
            if mr == MR && nr == NR {
                for i in 0..MR {
                    let r = c.add(i * ldc);
                    _mm256_storeu_ps(r, _mm256_add_ps(_mm256_loadu_ps(r), acc[2 * i]));
                    let r = r.add(V);
                    _mm256_storeu_ps(r, _mm256_add_ps(_mm256_loadu_ps(r), acc[2 * i + 1]));
                }
            } else {
                let mut t = [0f32; MR * NR];
                for i in 0..MR {
                    _mm256_storeu_ps(t.as_mut_ptr().add(i * NR), acc[2 * i]);
                    _mm256_storeu_ps(t.as_mut_ptr().add(i * NR + V), acc[2 * i + 1]);
                }
                for i in 0..mr {
                    for j in 0..nr {
                        *c.add(i * ldc + j) += t[i * NR + j];
                    }
                }
            }
        }
    }
}
