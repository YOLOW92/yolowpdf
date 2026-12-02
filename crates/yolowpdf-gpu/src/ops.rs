//! 与 `yolowpdf_infer::ops` 同语义的 GPU 算子。两层入口：
//! - `*_device`：输入输出都在显存，连续多个算子时不来回拷贝；
//! - `matmul`、`conv2d`、`activate`：收发主机内存，参数和返回布局同 CPU 版，方便直接替换与对照。
//!
//! 卷积的走法：每组一个输入通道（深度卷积）用直接内核；1×1、步长 1、不补边时输入本身就是 GEMM 的
//! B 矩阵；其余先 im2col 再批量 SGEMM（批次 = groups），最后加偏置。

use yolowpdf_infer::{Activation, Tensor};

use crate::Gpu;
use crate::buffer::{Args, DeviceBuffer};
use crate::driver::DevPtr;

/// 一维内核每块的线程数，与 `kernels/src/lib.rs` 的约定一致。
pub(crate) const BLOCK_1D: u32 = 256; // [策略] 256 线程/块：Pascal 每 SM 可驻留 2048 线程，8 块就能占满
/// 块级行归约内核线程数（LayerNorm / Softmax / SAM / DecoderAttn）。
pub(crate) const BLOCK_ROW_128: u32 = 128;
/// 块级宽词表归约内核线程数（CTC 摘要 / Argmax）。
pub(crate) const BLOCK_ROW_256: u32 = 256;
/// SGEMM 每块算的 C 子块边长与线程块边长，与 `kernels/src/gemm.rs` 一致。
const GEMM_TILE: usize = 64; // [推导] kernels/src/gemm.rs：BM = BN = 64
const GEMM_TILE_128: usize = 128; // [推导] kernels/src/gemm.rs：BM128 = BN128 = 128
const GEMM_SIDE: u32 = 16; // [推导] kernels/src/gemm.rs：每块 16×16 线程
/// 小 M 协作 GEMV 的线程组织（与 `kernels/src/gemm.rs` 一致）。
const GEMV_K_THREADS: u32 = 64;
const GEMV_ROWS_PER_BLK: usize = 4;
/// 网格 y、z 维的上限。
const GRID_YZ_MAX: usize = 65535; // [协议] CUDA 编程指南“算力表”：gridDim.y、gridDim.z ≤ 65535

/// 一次卷积的全部尺寸，与 `yolowpdf_infer::ops::conv2d` 的参数一一对应：
/// 输入 `[c, h, w]`，权重 `[o, c/groups, kh, kw]`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub o: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
}

impl ConvShape {
    /// 输出的 (OH, OW)，公式同 PyTorch。
    pub fn out_hw(&self) -> (usize, usize) {
        let oh =
            (self.h + 2 * self.pad.0 - self.dilation.0 * (self.kh - 1) - 1) / self.stride.0 + 1;
        let ow =
            (self.w + 2 * self.pad.1 - self.dilation.1 * (self.kw - 1) - 1) / self.stride.1 + 1;
        (oh, ow)
    }

    /// 要不要先 im2col：深度卷积走直接内核，1×1、步长 1、不补边时输入本身就是 GEMM 的 B。
    pub(crate) fn needs_col(&self) -> bool {
        let depthwise = self.c == self.groups;
        let direct = self.kh == 1 && self.kw == 1 && self.stride == (1, 1) && self.pad == (0, 0);
        !depthwise && !direct
    }

    /// 能不能走隐式卷积：步长 1、无空洞、不分组的普通卷积。输入补边后本身就是 GEMM 的 B，按核位置偏移指针，
    /// 拆成 kh·kw 次累加式 SGEMM。比 im2col 省下展开的显存（9×9 时差约 80 倍）和搬数据的时间。
    pub(crate) fn implicit(&self) -> bool {
        self.groups == 1
            && self.stride == (1, 1)
            && self.dilation == (1, 1)
            && self.c > 1
            && self.kh * self.kw > 1
    }

    /// 单个样本 im2col 展开后的元素数。
    pub(crate) fn col_len(&self) -> usize {
        let (oh, ow) = self.out_hw();
        self.c * self.kh * self.kw * oh * ow
    }

    /// 与 CPU 版相同的形状检查（不合法就 panic，属于调用方的编程错误）。
    fn check(&self) {
        assert!(
            self.groups > 0 && self.c.is_multiple_of(self.groups),
            "卷积输入通道 {} 不能被 groups {} 整除",
            self.c,
            self.groups
        );
        assert_eq!(
            self.o % self.groups,
            0,
            "输出通道 {} 不能被 groups {} 整除",
            self.o,
            self.groups
        );
        assert!(
            self.stride.0 > 0 && self.stride.1 > 0 && self.dilation.0 > 0 && self.dilation.1 > 0
        );
        assert!(self.kh > 0 && self.kw > 0, "卷积核为空");
        assert!(
            self.h + 2 * self.pad.0 > self.dilation.0 * (self.kh - 1)
                && self.w + 2 * self.pad.1 > self.dilation.1 * (self.kw - 1),
            "卷积核比补边后的输入还大"
        );
    }
}

/// `n` 个 f32 的字节数，用于设备地址的偏移。
fn bytes_of(n: usize) -> u64 {
    crate::pool::bytes(n)
}

pub(crate) fn blocks_1d(n: usize) -> u32 {
    u32::try_from(n.div_ceil(BLOCK_1D as usize)).expect("一维网格超出 u32")
}

impl Gpu {
    /// 批量 SGEMM：对 z ∈ 0..batch，`C_z[m×n] = A_z[m×k] · B_z[k×n]`，`A_z = a + z·sa`（单位：元素）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sgemm_raw(
        &self,
        a: DevPtr,
        b: DevPtr,
        c: DevPtr,
        (m, n, k): (usize, usize, usize),
        batch: usize,
        strides: (usize, usize, usize),
    ) -> Result<(), String> {
        self.sgemm_ext(a, b, c, (m, n, k), n, false, batch, strides)
    }

    /// 同 [`Gpu::sgemm_raw`]，B 的行距是 `ldb`，`accumulate` 时结果累加进 C。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sgemm_ext(
        &self,
        a: DevPtr,
        b: DevPtr,
        c: DevPtr,
        (m, n, k): (usize, usize, usize),
        ldb: usize,
        accumulate: bool,
        batch: usize,
        strides: (usize, usize, usize),
    ) -> Result<(), String> {
        self.sgemm_ext_bias(a, b, None, 0, c, (m, n, k), ldb, accumulate, batch, strides)
    }

    /// 批量 SGEMM（按 GPU SM 数动态分流 64×128 / 64×64），支持融合行/列偏置（`bias_mode`: 1 = 行，2 = 列）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sgemm_ext_bias(
        &self,
        a: DevPtr,
        b: DevPtr,
        bias: Option<DevPtr>,
        bias_mode: u32,
        c: DevPtr,
        (m, n, k): (usize, usize, usize),
        ldb: usize,
        accumulate: bool,
        batch: usize,
        (sa, sb, sc): (usize, usize, usize),
    ) -> Result<(), String> {
        if m == 0 || n == 0 || batch == 0 {
            return Ok(());
        }
        let gy_64 = m.div_ceil(GEMM_TILE);
        let gx_128 = n.div_ceil(GEMM_TILE_128);
        let use_64x128 = m >= 48
            && n >= 96
            && gy_64.saturating_mul(gx_128).saturating_mul(batch) >= self.sm_count.max(12);
        if use_64x128 && gy_64 <= GRID_YZ_MAX && batch <= GRID_YZ_MAX {
            let grid = (
                u32::try_from(gx_128).map_err(|e| e.to_string())?,
                gy_64 as u32,
                batch as u32,
            );
            let bm = if bias.is_some() {
                bias_mode as usize
            } else {
                0
            };
            let args = Args::default()
                .raw_ptr(a)
                .raw_ptr(b)
                .raw_ptr(bias.unwrap_or(0))
                .raw_ptr(c)
                .u32(m)
                .u32(n)
                .u32(k)
                .u32(ldb)
                .u32(accumulate as usize)
                .u32(bm)
                .u64(sa)
                .u64(sb)
                .u64(sc);
            return self.launch(self.k.sgemm_64x128, grid, (GEMM_SIDE, GEMM_SIDE, 1), args);
        }
        let gy = gy_64;
        if gy > GRID_YZ_MAX || batch > GRID_YZ_MAX {
            return Err(format!("SGEMM grid too large: M = {m}, batch {batch}"));
        }
        let grid = (
            u32::try_from(n.div_ceil(GEMM_TILE)).map_err(|e| e.to_string())?,
            gy as u32,
            batch as u32,
        );
        let args = Args::default()
            .raw_ptr(a)
            .raw_ptr(b)
            .raw_ptr(c)
            .u32(m)
            .u32(n)
            .u32(k)
            .u32(ldb)
            .u32(accumulate as usize)
            .u64(sa)
            .u64(sb)
            .u64(sc);
        self.launch(self.k.sgemm, grid, (GEMM_SIDE, GEMM_SIDE, 1), args)?;
        if let Some(bp) = bias {
            let total = batch * m * n;
            let (hw, wrap) = match bias_mode {
                1 => (n, m),
                2 => (1, n),
                _ => return Ok(()),
            };
            let bargs = Args::default()
                .raw_ptr(c)
                .raw_ptr(bp)
                .u32(hw)
                .u32(wrap)
                .u32(total);
            self.launch(
                self.k.add_bias,
                (blocks_1d(total), 1, 1),
                (BLOCK_1D, 1, 1),
                bargs,
            )?;
        }
        Ok(())
    }

    /// 右转置线性层 `C[M,N] = A[M,K] · W[N,K]^T + bias[N]`（原生 BF16/F32，自适应分流 GEMV / Tensor Core MMA / 64×128 / 64×64）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_nt_raw(
        &self,
        a: DevPtr,
        w: DevPtr,
        is_bf16: bool,
        bias: Option<DevPtr>,
        c: DevPtr,
        (m, n, k): (usize, usize, usize),
        batch: usize,
        (sa, sc): (usize, usize),
    ) -> Result<(), String> {
        if m == 0 || n == 0 || batch == 0 {
            return Ok(());
        }
        if batch == 1 && m <= 8 {
            let gx = u32::try_from(n.div_ceil(GEMV_ROWS_PER_BLK)).map_err(|e| e.to_string())?;
            let f = if is_bf16 {
                self.k.gemv_nt_bf16
            } else {
                self.k.gemv_nt_f32
            };
            let args = Args::default()
                .raw_ptr(a)
                .raw_ptr(w)
                .raw_ptr(bias.unwrap_or(0))
                .raw_ptr(c)
                .u32(m)
                .u32(n)
                .u32(k)
                .u32(bias.is_some() as usize);
            return self.launch(
                f,
                (gx, 1, 1),
                (GEMV_K_THREADS, GEMV_ROWS_PER_BLK as u32, 1),
                args,
            );
        }
        // Ampere / Ada / Hopper / Blackwell (sm_80..sm_120: RTX 30/40/50 & A100/L4/H100/B200) 原生 BF16 Tensor Core 路径
        if is_bf16
            && self.use_tc_bf16
            && m >= 16
            && n >= 16
            && k >= 16
            && let Some(mma_fn) = self.k.mma_nt_bf16
        {
            let gy = m.div_ceil(GEMM_TILE);
            if gy <= GRID_YZ_MAX && batch <= GRID_YZ_MAX {
                let grid = (
                    u32::try_from(n.div_ceil(GEMM_TILE)).map_err(|e| e.to_string())?,
                    gy as u32,
                    batch as u32,
                );
                let args = Args::default()
                    .raw_ptr(a)
                    .raw_ptr(w)
                    .raw_ptr(bias.unwrap_or(0))
                    .raw_ptr(c)
                    .u32(m)
                    .u32(n)
                    .u32(k)
                    .u32(bias.is_some() as usize)
                    .u64(sa)
                    .u64(sc);
                return self.launch(mma_fn, grid, (128, 1, 1), args);
            }
        }
        let gy_64 = m.div_ceil(GEMM_TILE);
        let gx_128 = n.div_ceil(GEMM_TILE_128);
        let use_64x128 = m >= 48
            && n >= 96
            && gy_64.saturating_mul(gx_128).saturating_mul(batch) >= self.sm_count.max(12);
        if use_64x128 && gy_64 <= GRID_YZ_MAX && batch <= GRID_YZ_MAX {
            let grid = (
                u32::try_from(gx_128).map_err(|e| e.to_string())?,
                gy_64 as u32,
                batch as u32,
            );
            let f = if is_bf16 {
                self.k.sgemm_nt_64x128_bf16
            } else {
                self.k.sgemm_nt_64x128_f32
            };
            let args = Args::default()
                .raw_ptr(a)
                .raw_ptr(w)
                .raw_ptr(bias.unwrap_or(0))
                .raw_ptr(c)
                .u32(m)
                .u32(n)
                .u32(k)
                .u32(bias.is_some() as usize)
                .u64(sa)
                .u64(sc);
            return self.launch(f, grid, (GEMM_SIDE, GEMM_SIDE, 1), args);
        }
        let gy = gy_64;
        if gy > GRID_YZ_MAX || batch > GRID_YZ_MAX {
            return Err(format!("linear_nt grid too large: M = {m}, batch {batch}"));
        }
        let grid = (
            u32::try_from(n.div_ceil(GEMM_TILE)).map_err(|e| e.to_string())?,
            gy as u32,
            batch as u32,
        );
        let f = if is_bf16 {
            self.k.sgemm_nt_bf16
        } else {
            self.k.sgemm_nt_f32
        };
        let args = Args::default()
            .raw_ptr(a)
            .raw_ptr(w)
            .raw_ptr(bias.unwrap_or(0))
            .raw_ptr(c)
            .u32(m)
            .u32(n)
            .u32(k)
            .u32(bias.is_some() as usize)
            .u64(sa)
            .u64(sc);
        self.launch(f, grid, (GEMM_SIDE, GEMM_SIDE, 1), args)
    }

    /// `c[m×n] = a[m×k] · b[k×n]`，三者都在显存、行优先。
    pub fn gemm_device(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        c: &mut DeviceBuffer<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        assert!(
            a.len() == m * k && b.len() == k * n && c.len() == m * n,
            "矩阵乘的显存长度与 m、n、k 不符"
        );
        self.sgemm_raw(a.ptr(), b.ptr(), c.ptr(), (m, n, k), 1, (0, 0, 0))
    }

    /// 二维卷积，输入、权重、偏置、输出都在显存。返回 `[o, OH, OW]` 的新显存。
    pub fn conv2d_device(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        bias: Option<&DeviceBuffer<'_>>,
        s: &ConvShape,
    ) -> Result<DeviceBuffer<'_>, String> {
        let (oh, ow) = s.out_hw();
        let mut out = self.alloc(s.o * oh * ow)?;
        self.conv2d_device_into(x, w, bias, s, &mut out)?;
        Ok(out)
    }

    /// 同 [`Gpu::conv2d_device`]，结果写进调用方给的显存 `out`（长度 `o·OH·OW`），省一次分配；
    /// 连续推理时可以复用输出缓冲。im2col 的临时显存仍在每次调用里分配。
    pub fn conv2d_device_into(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        bias: Option<&DeviceBuffer<'_>>,
        s: &ConvShape,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<(), String> {
        s.check();
        let cg = s.c / s.groups;
        assert_eq!(x.len(), s.c * s.h * s.w, "输入长度与形状不符");
        assert_eq!(w.len(), s.o * cg * s.kh * s.kw, "权重长度与形状不符");
        assert!(
            bias.is_none_or(|b| b.len() == s.o),
            "偏置长度与输出通道数不符"
        );
        let (oh, ow) = s.out_hw();
        let ohw = oh * ow;
        assert_eq!(out.len(), s.o * ohw, "输出显存长度与形状不符");
        // 卷积内核用 u32 拆下标（kernels/src/conv.rs），输出与 im2col 展开的元素数都要小于 2³²
        let col_len = s.c * s.kh * s.kw * ohw;
        if out.len() > u32::MAX as usize || col_len > u32::MAX as usize {
            return Err(format!(
                "convolution too large: {} output and {col_len} unfolded elements exceed 2^32",
                out.len()
            ));
        }
        let col = if s.needs_col() {
            Some(self.alloc(col_len)?)
        } else {
            None
        };
        self.conv_raw(
            x.ptr(),
            w.ptr(),
            bias.map(|b| b.ptr()),
            s,
            1,
            out.ptr(),
            col.as_ref().map(|c| c.ptr()),
        )?;
        // col 在这里释放：cuMemFree 会等用到它的内核跑完
        drop(col);
        Ok(())
    }

    /// 一批 `n` 个样本的卷积，全部用设备地址：`x` 是 `[n, c, h, w]`，`out` 是 `[n, o, OH, OW]`，
    /// 权重和偏置各样本共用；`col` 是 im2col 的临时缓冲（`n·col_len` 个元素），不需要时为 None。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_raw(
        &self,
        x: DevPtr,
        w: DevPtr,
        bias: Option<DevPtr>,
        s: &ConvShape,
        n: usize,
        out: DevPtr,
        col: Option<DevPtr>,
    ) -> Result<(), String> {
        s.check();
        let cg = s.c / s.groups;
        let og = s.o / s.groups;
        let (oh, ow) = s.out_hw();
        let ohw = oh * ow;
        let total = n * s.o * ohw;
        let geom = |a: Args| {
            a.u32(s.h)
                .u32(s.w)
                .u32(s.kh)
                .u32(s.kw)
                .u32(s.stride.0)
                .u32(s.stride.1)
                .u32(s.pad.0)
                .u32(s.pad.1)
                .u32(s.dilation.0)
                .u32(s.dilation.1)
                .u32(oh)
                .u32(ow)
        };
        if cg == 1 {
            // 深度卷积：直接内核，偏置在内核里加；权重、偏置按 oc % o 取，各样本共用
            let args = Args::default()
                .raw_ptr(x)
                .raw_ptr(w)
                .raw_ptr(bias.unwrap_or(0))
                .raw_ptr(out)
                .u32(n * s.o)
                .u32(og)
                .u32(s.o)
                .u32(bias.is_some() as usize);
            return self.launch(
                self.k.depthwise,
                (blocks_1d(total), 1, 1),
                (BLOCK_1D, 1, 1),
                geom(args),
            );
        }
        let kk = cg * s.kh * s.kw; // GEMM 的 K：每组一个输出元素用到的输入个数
        let b = match col {
            None => x, // 1×1：x 的 [c, h·w] 本身就是 B
            Some(col) => {
                let len = n * s.col_len();
                let args = geom(Args::default().raw_ptr(x).raw_ptr(col).u32(n * s.c));
                self.launch(
                    self.k.im2col,
                    (blocks_1d(len), 1, 1),
                    (BLOCK_1D, 1, 1),
                    args,
                )?;
                col
            }
        };
        // 组 g：A = 权重第 g·og 行起的 [og, kk]；B = 第 g·kk 行起的 [kk, ohw]；C = 输出第 g·og 个通道起
        let (sb, sc) = (kk * ohw, og * ohw);
        if s.groups == 1 {
            // 批次沿 z 维：权重不动（sa = 0），B、C 按样本走；groups==1 时可直接融合行偏置
            self.sgemm_ext_bias(
                w,
                b,
                bias,
                1,
                out,
                (og, ohw, kk),
                ohw,
                false,
                n,
                (0, sb, sc),
            )?;
        } else {
            // 分组又有批次：每个样本一次，A 的步长已被组占用
            for z in 0..n {
                let off = |per: usize| bytes_of(z * s.groups * per);
                self.sgemm_raw(
                    w,
                    b + off(sb),
                    out + off(sc),
                    (og, ohw, kk),
                    s.groups,
                    (og * kk, sb, sc),
                )?;
            }
            if let Some(bias) = bias {
                let args = Args::default()
                    .raw_ptr(out)
                    .raw_ptr(bias)
                    .u32(ohw)
                    .u32(s.o)
                    .u32(total);
                self.launch(
                    self.k.add_bias,
                    (blocks_1d(total), 1, 1),
                    (BLOCK_1D, 1, 1),
                    args,
                )?;
            }
        }
        Ok(())
    }

    /// 原地激活，语义同 `Activation::apply`。
    pub fn activate_device(&self, x: &mut DeviceBuffer<'_>, act: Activation) -> Result<(), String> {
        let f = match act {
            Activation::Identity => return Ok(()),
            Activation::Relu => self.k.relu,
            Activation::Silu => self.k.silu,
            Activation::Gelu => self.k.gelu,
            Activation::HardSigmoid => self.k.hardsigmoid,
            Activation::Sigmoid => self.k.sigmoid,
        };
        let args = Args::default().ptr(x).u32(x.len());
        self.launch(f, (blocks_1d(x.len()), 1, 1), (BLOCK_1D, 1, 1), args)
    }

    /// 原地加偏置：`x` 是 `[C, hw]`，`x[c, i] += bias[c]`。
    pub fn add_bias_device(
        &self,
        x: &mut DeviceBuffer<'_>,
        bias: &DeviceBuffer<'_>,
        hw: usize,
    ) -> Result<(), String> {
        assert_eq!(x.len(), bias.len() * hw, "偏置长度与张量形状不符");
        let args = Args::default()
            .ptr(x)
            .ptr(bias)
            .u32(hw)
            .u32(bias.len())
            .u32(x.len());
        self.launch(
            self.k.add_bias,
            (blocks_1d(x.len()), 1, 1),
            (BLOCK_1D, 1, 1),
            args,
        )
    }

    /// 矩阵乘（同 `yolowpdf_infer::ops::matmul`）：`a` 是 `[M, K]`，`b` 是 `[K, N]`，返回 `[M, N]` 行优先。
    pub fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Vec<f32>, String> {
        let (m, k) = a.tc();
        let (kb, n) = b.tc();
        assert_eq!(k, kb, "矩阵乘的内维不同");
        let (da, db) = (self.upload(&a.data)?, self.upload(&b.data)?);
        let mut dc = self.alloc(m * n)?;
        self.gemm_device(&da, &db, &mut dc, m, n, k)?;
        dc.to_vec()
    }

    /// 二维卷积（同 `yolowpdf_infer::ops::conv2d`）：`x` 是 `[C, H, W]`，`w` 是 `[O, C/groups, kh, kw]`；
    /// 返回 `[O, OH, OW]` 行优先的数据。
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&[f32]>,
        stride: (usize, usize),
        pad: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> Result<Vec<f32>, String> {
        let (c, h, wd) = x.chw();
        // [协议] 卷积权重是 4 维 [O, C/groups, kh, kw]（PyTorch Conv2d.weight 的布局）
        assert_eq!(w.shape.len(), 4, "卷积权重要 [O, C/groups, kh, kw]");
        let s = ConvShape {
            c,
            h,
            w: wd,
            o: w.shape[0],
            kh: w.shape[2],
            kw: w.shape[3],
            stride,
            pad,
            dilation,
            groups,
        };
        assert_eq!(
            c,
            w.shape[1] * groups,
            "卷积输入通道 {c} 与权重 {}×{groups} 不符",
            w.shape[1]
        );
        let dx = self.upload(&x.data)?;
        let dw = self.upload(&w.data)?;
        let db = bias.map(|b| self.upload(b)).transpose()?;
        self.conv2d_device(&dx, &dw, db.as_ref(), &s)?.to_vec()
    }

    /// 原地激活一段主机内存（同 `Activation::apply_all`）。
    pub fn activate(&self, x: &mut [f32], act: Activation) -> Result<(), String> {
        if act == Activation::Identity {
            return Ok(());
        }
        let mut d = self.upload(x)?;
        self.activate_device(&mut d, act)?;
        d.copy_to_host(x)
    }

    /// `sm_80+`（RTX 30/40/50 & A100/L4/H100/B200）启动自检：用非整倍尺寸 `(37, 29, 53)` + bias
    /// 实跑一次 `mma_nt_bf16`，与 CPU 精确 BF16 参照比对，通过才开启 Tensor Core 加速，否则静默退回 CUDA Core。
    pub(crate) fn verify_mma_bf16(&self) -> bool {
        let Some(mma_fn) = self.k.mma_nt_bf16 else {
            return false;
        };
        let (m, n, k) = (37usize, 29usize, 53usize);
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.125)
            .collect();
        let w_u16: Vec<u16> = (0..n * k)
            .map(|i| {
                let v = (((i * 13 + 7) % 19) as f32 - 9.0) * 0.125;
                let u = v.to_bits();
                (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 14.0) * 0.25).collect();
        let (Ok(da), Ok(dw), Ok(db), Ok(dc)) = (
            self.upload(&a),
            self.upload_u16(&w_u16),
            self.upload(&bias),
            self.alloc(m * n),
        ) else {
            return false;
        };
        let grid = (
            n.div_ceil(GEMM_TILE) as u32,
            m.div_ceil(GEMM_TILE) as u32,
            1,
        );
        let args = Args::default()
            .raw_ptr(da.ptr())
            .raw_ptr(dw.ptr())
            .raw_ptr(db.ptr())
            .raw_ptr(dc.ptr())
            .u32(m)
            .u32(n)
            .u32(k)
            .u32(1)
            .u64(0)
            .u64(0);
        if self.launch(mma_fn, grid, (128, 1, 1), args).is_err() {
            return false;
        }
        let Ok(got) = dc.to_vec() else {
            return false;
        };
        // 精确 BF16-rounded 参照
        let round_bf16 = |v: f32| -> f32 {
            let u = v.to_bits();
            let h = (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16;
            f32::from_bits((h as u32) << 16)
        };
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = round_bf16(a[i * k + p]);
                    let wv = f32::from_bits((w_u16[j * k + p] as u32) << 16);
                    acc += av * wv;
                }
                let want = acc + bias[j];
                let g = got[i * n + j];
                if !g.is_finite() || (g - want).abs() > 1e-2 * want.abs().max(1.0) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    /// 软件级仿真 `kernels/src/gemm.rs::mma_nt_bf16` 的精确 PTX ISA `mma.sync.aligned.m16n8k16.row.col`
    /// 线程与寄存器片段映射，证明 `sm_80..sm_120` Tensor Core 索引数学零偏差。
    #[test]
    fn mma_nt_bf16_fragment_layout_matches_reference() {
        const STRIDE_U16: usize = 24;
        const STRIDE_U32: usize = 12;
        let bf16_rn = |v: f32| -> u16 {
            let u = v.to_bits();
            (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16
        };
        let to_f32 = |h: u16| f32::from_bits((h as u32) << 16);

        // 严格按 NVIDIA PTX ISA 8.x mma.m16n8k16.row.col.f32.bf16.bf16.f32 硬件语义执行 32 线程 warp
        let hw_mma =
            |a_regs: &[[u32; 4]; 32], b_regs: &[[u32; 2]; 32], d_regs: &mut [[f32; 4]; 32]| {
                let mut a_mat = [[0.0f32; 16]; 16];
                let mut b_mat = [[0.0f32; 8]; 16]; // [K=16, N=8]
                #[allow(clippy::needless_range_loop)]
                for lane in 0..32usize {
                    let g = lane >> 2;
                    let tg = lane & 3;
                    let unpack = |r: u32| (to_f32((r & 0xFFFF) as u16), to_f32((r >> 16) as u16));
                    let (a0, a1) = unpack(a_regs[lane][0]);
                    let (a2, a3) = unpack(a_regs[lane][1]);
                    let (a4, a5) = unpack(a_regs[lane][2]);
                    let (a6, a7) = unpack(a_regs[lane][3]);
                    a_mat[g][2 * tg] = a0;
                    a_mat[g][2 * tg + 1] = a1;
                    a_mat[g + 8][2 * tg] = a2;
                    a_mat[g + 8][2 * tg + 1] = a3;
                    a_mat[g][2 * tg + 8] = a4;
                    a_mat[g][2 * tg + 9] = a5;
                    a_mat[g + 8][2 * tg + 8] = a6;
                    a_mat[g + 8][2 * tg + 9] = a7;

                    let (b0, b1) = unpack(b_regs[lane][0]);
                    let (b2, b3) = unpack(b_regs[lane][1]);
                    b_mat[2 * tg][g] = b0;
                    b_mat[2 * tg + 1][g] = b1;
                    b_mat[2 * tg + 8][g] = b2;
                    b_mat[2 * tg + 9][g] = b3;
                }
                #[allow(clippy::needless_range_loop)]
                for lane in 0..32usize {
                    let g = lane >> 2;
                    let tg = lane & 3;
                    for (slot, (r, c)) in [
                        (g, 2 * tg),
                        (g, 2 * tg + 1),
                        (g + 8, 2 * tg),
                        (g + 8, 2 * tg + 1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let mut sum = d_regs[lane][slot];
                        for k in 0..16 {
                            sum += a_mat[r][k] * b_mat[k][c];
                        }
                        d_regs[lane][slot] = sum;
                    }
                }
            };

        let (m, n, k) = (73usize, 69usize, 53usize);
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 29 + 5) % 31) as f32 - 15.0) * 0.1)
            .collect();
        let w: Vec<u16> = (0..n * k)
            .map(|i| bf16_rn((((i * 19 + 11) % 27) as f32 - 13.0) * 0.1))
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 30.0) * 0.07).collect();
        let mut out = vec![0.0f32; m * n];

        for by in 0..m.div_ceil(64) {
            for bx in 0..n.div_ceil(64) {
                let (row0, col0) = (by * 64, bx * 64);
                let mut acc = [[[[0.0f32; 4]; 32]; 8]; 4]; // [warp][tile 0..8][lane][4]
                let mut kk = 0;
                while kk < k {
                    let mut s_a = [0u16; 64 * STRIDE_U16];
                    let mut s_b = [0u16; 64 * STRIDE_U16];
                    for tid in 0..128 {
                        for r in 0..8 {
                            let idx = tid + r * 128;
                            let (i, p) = (idx >> 4, idx & 15);
                            let (gi, gp) = (row0 + i, kk + p);
                            s_a[i * STRIDE_U16 + p] = if gi < m && gp < k {
                                bf16_rn(a[gi * k + gp])
                            } else {
                                0
                            };
                            let gj = col0 + i;
                            s_b[i * STRIDE_U16 + p] =
                                if gj < n && gp < k { w[gj * k + gp] } else { 0 };
                        }
                    }
                    let load_u32 = |s: &[u16], u32_idx: usize| -> u32 {
                        let lo = s[u32_idx * 2] as u32;
                        let hi = s[u32_idx * 2 + 1] as u32;
                        lo | (hi << 16)
                    };
                    #[allow(clippy::needless_range_loop)]
                    for warp in 0..4usize {
                        let warp_m = (warp >> 1) * 32;
                        let warp_n = (warp & 1) * 32;
                        for wm in 0..2usize {
                            let mut a_r = [[0u32; 4]; 32];
                            #[allow(clippy::needless_range_loop)]
                            for lane in 0..32 {
                                let (g, tg) = (lane >> 2, lane & 3);
                                let rm0 = warp_m + wm * 16 + g;
                                let rm1 = rm0 + 8;
                                a_r[lane] = [
                                    load_u32(&s_a, rm0 * STRIDE_U32 + tg),
                                    load_u32(&s_a, rm1 * STRIDE_U32 + tg),
                                    load_u32(&s_a, rm0 * STRIDE_U32 + tg + 4),
                                    load_u32(&s_a, rm1 * STRIDE_U32 + tg + 4),
                                ];
                            }
                            for wn in 0..4usize {
                                let mut b_r = [[0u32; 2]; 32];
                                #[allow(clippy::needless_range_loop)]
                                for lane in 0..32 {
                                    let (g, tg) = (lane >> 2, lane & 3);
                                    let cn = warp_n + wn * 8 + g;
                                    b_r[lane] = [
                                        load_u32(&s_b, cn * STRIDE_U32 + tg),
                                        load_u32(&s_b, cn * STRIDE_U32 + tg + 4),
                                    ];
                                }
                                hw_mma(&a_r, &b_r, &mut acc[warp][wm * 4 + wn]);
                            }
                        }
                    }
                    kk += 16;
                }
                #[allow(clippy::needless_range_loop)]
                for warp in 0..4usize {
                    let warp_m = (warp >> 1) * 32;
                    let warp_n = (warp & 1) * 32;
                    for wm in 0..2usize {
                        for wn in 0..4usize {
                            #[allow(clippy::needless_range_loop)]
                            for lane in 0..32 {
                                let (g, tg) = (lane >> 2, lane & 3);
                                let (r0, r1) =
                                    (row0 + warp_m + wm * 16 + g, row0 + warp_m + wm * 16 + g + 8);
                                let (g0, g1) = (
                                    col0 + warp_n + wn * 8 + tg * 2,
                                    col0 + warp_n + wn * 8 + tg * 2 + 1,
                                );
                                let d = acc[warp][wm * 4 + wn][lane];
                                if r0 < m {
                                    if g0 < n {
                                        out[r0 * n + g0] = d[0] + bias[g0];
                                    }
                                    if g1 < n {
                                        out[r0 * n + g1] = d[1] + bias[g1];
                                    }
                                }
                                if r1 < m {
                                    if g0 < n {
                                        out[r1 * n + g0] = d[2] + bias[g0];
                                    }
                                    if g1 < n {
                                        out[r1 * n + g1] = d[3] + bias[g1];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0f32;
                for p in 0..k {
                    want += to_f32(bf16_rn(a[i * k + p])) * to_f32(w[j * k + p]);
                }
                want += bias[j];
                let got = out[i * n + j];
                assert!(
                    (got - want).abs() < 1e-4,
                    "({i},{j}): got={got} want={want}"
                );
            }
        }
    }
}
