//! 显存里的批量执行器：实现 `yolowpdf_infer::exec::Exec`，模型的一次前向全程留在显存，只在两头传输。
//!
//! **拼批和结果一致。** 一批 N 个样本存成 `[N, C, H, W]`，W 是这批最宽的；每个句柄记着各样本的
//! 有效宽度。CPU 单张推理时，卷积窗口越过右边界读到的是 0，所以这里每层卷积、池化之后把有效宽度以外
//! 的列清零（`zero_cols`），下一层读到的就和单张时的补边完全一样；全局平均只算有效列；注意力的
//! softmax 只在有效长度上做。这样拼批的结果和单张只差浮点舍入，而不是 PaddleOCR 式的“补到一样宽”
//! （那种做法结果随同批的其他样本变化）。
//!
//! **出错不 panic。** 分配或启动失败后记下第一个错误，之后的算子只维护形状、不再动显存，
//! 模型代码不用到处处理 `Result`，整批在 [`BatchExec::finish`] 时报告。
//!
//! **试算。** [`Ctx::dry`] 走同样的代码但不碰显存，只记峰值，批大小就是这样按空闲显存推出来的。

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use yolowpdf_infer::{Conv2d, RawTensor, Tensor, WeightData};

use crate::Gpu;
use crate::buffer::{Args, DeviceBuffer};
use crate::driver::{DevPtr, Handle};
use crate::ops::{BLOCK_1D, BLOCK_ROW_128, BLOCK_ROW_256, blocks_1d};
use crate::pool::{OOM_TAG, Pool, bytes, capacity_class};

/// 拥有权重的对象（模型）。权重缓存按地址查，缓存项持有它，地址在缓存存续期间就一直有效。
pub type Owner = Arc<dyn Any + Send + Sync>;

/// 一个权重缓存项。
struct Cached<'g> {
    buf: DeviceBuffer<'g>,
    /// 只为保活。
    _owner: Owner,
}

/// 权重缓存键：`(主机地址, 元素数, 格式标签)`；标签 0 = F32，1 = 隐式卷积重排 F32，2 = BF16，3 = BF16 升精度 F32。
type WeightKey = (usize, usize, u8);

/// 工人线程上的长期状态：显存池和权重缓存。
pub struct Ctx<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) pool: RefCell<Pool<'g>>,
    weights: RefCell<HashMap<WeightKey, Cached<'g>>>,
    pub(crate) hashed: RefCell<HashMap<u64, DeviceBuffer<'g>>>,
    weight_bytes: Cell<u64>,
}

impl<'g> Ctx<'g> {
    pub fn new(gpu: &'g Gpu) -> Ctx<'g> {
        Ctx {
            gpu,
            pool: RefCell::new(Pool::new()),
            weights: RefCell::new(HashMap::new()),
            hashed: RefCell::new(HashMap::new()),
            weight_bytes: Cell::new(0),
        }
    }

    pub fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    /// 真正执行的批量执行器。`owner` 是拥有权重的模型。
    pub fn exec<'c>(&'c self, n: usize, owner: Owner) -> BatchExec<'c, 'g> {
        BatchExec::new(self, n, owner, false)
    }

    /// 试算：不碰显存，只记显存峰值。
    pub fn dry<'c>(&'c self, n: usize, owner: Owner) -> BatchExec<'c, 'g> {
        BatchExec::new(self, n, owner, true)
    }

    /// 自上次 [`Ctx::reset_peak`] 以来占用显存的峰值（缓冲池 + 权重，字节）。
    pub fn peak_bytes(&self) -> u64 {
        self.pool.borrow().peak() + self.weight_bytes.get()
    }

    /// 真正需要的显存峰值：在用的张量 + 权重（不含池里闲着的，字节）。
    pub fn needed_bytes(&self) -> u64 {
        self.pool.borrow().in_use_peak() + self.weight_bytes.get()
    }

    pub fn reset_peak(&self) {
        self.pool.borrow_mut().reset_peak();
    }

    /// 现在能用于工作内存的显存：驱动报告的空闲量加上池里闲着的。
    pub fn available_bytes(&self) -> Result<u64, String> {
        Ok(self.gpu.memory_free()? + self.pool.borrow().idle())
    }

    /// 把 F32 权重传上显存（已在就直接返回），`Err` 时已经试过腾出缓冲池。
    fn weight(
        &self,
        key: WeightKey,
        make: impl FnOnce() -> Vec<f32>,
        owner: &Owner,
    ) -> Result<DevPtr, String> {
        if let Some(c) = self.weights.borrow().get(&key) {
            return Ok(c.buf.ptr());
        }
        let data = make();
        let buf = self.upload_or_trim(&data)?;
        let ptr = buf.ptr();
        self.count_weight(data.len());
        self.weights.borrow_mut().insert(
            key,
            Cached {
                buf,
                _owner: owner.clone(),
            },
        );
        Ok(ptr)
    }

    /// 把原生 BF16（`u16`）权重按半体积传上显存（已在就直接返回）。
    fn weight_u16(&self, key: WeightKey, data: &[u16], owner: &Owner) -> Result<DevPtr, String> {
        if let Some(c) = self.weights.borrow().get(&key) {
            return Ok(c.buf.ptr());
        }
        let buf = self.upload_u16_or_trim(data)?;
        let ptr = buf.ptr();
        self.count_weight_bytes(data.len() as u64 * 2);
        self.weights.borrow_mut().insert(
            key,
            Cached {
                buf,
                _owner: owner.clone(),
            },
        );
        Ok(ptr)
    }

    /// 记下又有 `len` 个 f32 的权重常驻显存。
    pub(crate) fn count_weight(&self, len: usize) {
        self.count_weight_bytes(bytes(len));
    }

    /// 记下又有 `n_bytes` 字节的权重常驻显存。
    pub(crate) fn count_weight_bytes(&self, n_bytes: u64) {
        self.weight_bytes.set(self.weight_bytes.get() + n_bytes);
    }

    /// 上传 F32；显存不够时腾掉缓冲池的空闲部分再试一次。
    pub(crate) fn upload_or_trim(&self, data: &[f32]) -> Result<DeviceBuffer<'g>, String> {
        self.gpu.upload(data).or_else(|_| {
            self.pool.borrow_mut().trim();
            self.gpu.upload(data).map_err(|e| {
                format!(
                    "{OOM_TAG}: uploading {} bytes of weights failed ({e})",
                    bytes(data.len())
                )
            })
        })
    }

    /// 上传 BF16（`u16`）；显存不够时腾掉缓冲池的空闲部分再试一次。
    pub(crate) fn upload_u16_or_trim(&self, data: &[u16]) -> Result<DeviceBuffer<'g>, String> {
        self.gpu.upload_u16(data).or_else(|_| {
            self.pool.borrow_mut().trim();
            self.gpu.upload_u16(data).map_err(|e| {
                format!(
                    "{OOM_TAG}: uploading {} bytes of bf16 weights failed ({e})",
                    data.len() as u64 * 2
                )
            })
        })
    }
}

/// 试算时的计数。
#[derive(Default)]
struct DryStats {
    live: Cell<u64>,
    peak: Cell<u64>,
}

/// 显存里的一个批量张量。
pub struct DevTensor<'c, 'g> {
    /// 试算或出错后为 None。
    buf: Option<DeviceBuffer<'g>>,
    cap: usize,
    pool: &'c RefCell<Pool<'g>>,
    dry: Option<Rc<DryStats>>,
    pub(crate) shape: Vec<usize>,
    /// 每个样本的有效宽度（图像特征是 W，序列是 T）。
    pub(crate) widths: Rc<Vec<u32>>,
}

impl DevTensor<'_, '_> {
    /// 设备地址；试算或出错后是 0（这时不会启动内核）。
    pub(crate) fn ptr(&self) -> DevPtr {
        self.buf.as_ref().map_or(0, |b| b.ptr())
    }
}

impl Drop for DevTensor<'_, '_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            self.pool.borrow_mut().give(self.cap, b);
        }
        if let Some(d) = &self.dry {
            d.live.set(d.live.get() - bytes(self.cap));
        }
    }
}

/// 一次批量前向的执行器。一批一个，用完检查 [`BatchExec::finish`]。
pub struct BatchExec<'c, 'g> {
    pub(crate) ctx: &'c Ctx<'g>,
    pub(crate) n: usize,
    owner: Owner,
    dry: Option<Rc<DryStats>>,
    /// 试算时还不在显存里的权重字节数。
    dry_weights: RefCell<HashMap<WeightKey, u64>>,
    err: RefCell<Option<String>>,
    /// 各样本有效宽度上传后的显存，同样的宽度只传一次。
    masks: RefCell<HashMap<Vec<u32>, DeviceBuffer<'g>>>,
}

impl Drop for BatchExec<'_, '_> {
    fn drop(&mut self) {
        // 这一批没用到的容量档不留：下一批宽度相近时还能复用，差得远的不再占着显存
        if self.dry.is_none() {
            self.ctx.pool.borrow_mut().end_batch();
        }
    }
}

impl<'c, 'g> BatchExec<'c, 'g> {
    fn new(ctx: &'c Ctx<'g>, n: usize, owner: Owner, dry: bool) -> BatchExec<'c, 'g> {
        BatchExec {
            ctx,
            n,
            owner,
            dry: dry.then(Rc::default),
            dry_weights: RefCell::new(HashMap::new()),
            err: RefCell::new(None),
            masks: RefCell::new(HashMap::new()),
        }
    }

    /// 还能不能真的动显存。
    pub(crate) fn live(&self) -> bool {
        self.dry.is_none() && self.err.borrow().is_none()
    }

    /// 记下第一个错误。
    pub(crate) fn fail(&self, e: String) {
        self.err.borrow_mut().get_or_insert(e);
    }

    pub(crate) fn check(&self, r: Result<(), String>) {
        if let Err(e) = r {
            self.fail(e);
        }
    }

    /// 等已提交的工作跑完，报告这一批有没有出错。
    pub fn finish(&self) -> Result<(), String> {
        if self.live() {
            self.check(self.ctx.gpu.synchronize());
        }
        match self.err.borrow().as_ref() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// 试算的结果：(工作内存峰值, 还没上显存的权重)，字节。真正执行时恒为 0。
    pub fn dry_usage(&self) -> (u64, u64) {
        let peak = self.dry.as_ref().map_or(0, |d| d.peak.get());
        (peak, self.dry_weights.borrow().values().sum())
    }

    /// 分配一个张量。`len` 超过 u32 范围也当显存不足：内核的下标是 u32，减小批次就能跑。
    pub(crate) fn alloc(
        &self,
        len: usize,
        shape: Vec<usize>,
        widths: Rc<Vec<u32>>,
    ) -> DevTensor<'c, 'g> {
        let cap = capacity_class(len);
        if len > u32::MAX as usize {
            self.fail(format!(
                "{OOM_TAG}: tensor of {len} elements exceeds the kernels' u32 indices"
            ));
        }
        let mut t = DevTensor {
            buf: None,
            cap,
            pool: &self.ctx.pool,
            dry: None,
            shape,
            widths,
        };
        if let Some(d) = &self.dry {
            d.live.set(d.live.get() + bytes(cap));
            d.peak.set(d.peak.get().max(d.live.get()));
            t.dry = Some(d.clone());
        } else if self.live() {
            match self.ctx.pool.borrow_mut().take(self.ctx.gpu, cap) {
                Ok(b) => t.buf = Some(b),
                Err(e) => self.fail(e),
            }
        }
        t
    }

    /// 权重的设备地址；试算时只累计大小。
    pub(crate) fn weight(&self, data: &[f32]) -> DevPtr {
        self.weight_keyed((data.as_ptr() as usize, data.len(), 0), || data.to_vec())
    }

    /// 原生 BF16/F32 权重的设备地址与 `is_bf16` 标记（BF16 按半体积常驻显存）。
    pub(crate) fn weight_raw(&self, t: &RawTensor) -> (DevPtr, bool) {
        match &t.data {
            WeightData::F32(v) => (self.weight(v), false),
            WeightData::Bf16(v) => {
                let key: WeightKey = (v.as_ptr() as usize, v.len(), 2);
                if self.dry.is_some() {
                    if !self.ctx.weights.borrow().contains_key(&key) {
                        self.dry_weights
                            .borrow_mut()
                            .insert(key, v.len() as u64 * 2);
                    }
                    return (0, true);
                }
                if !self.live() {
                    return (0, true);
                }
                let ptr = self
                    .ctx
                    .weight_u16(key, v, &self.owner)
                    .unwrap_or_else(|e| {
                        self.fail(e);
                        0
                    });
                (ptr, true)
            }
        }
    }

    /// 把 `RawTensor` 保证以 F32 形式常驻显存（仅在混合 dtype 兜底时用）。
    fn weight_raw_as_f32(&self, t: &RawTensor) -> DevPtr {
        match &t.data {
            WeightData::F32(v) => self.weight(v),
            WeightData::Bf16(v) => {
                self.weight_keyed((v.as_ptr() as usize, v.len(), 3), || t.data.to_f32_vec())
            }
        }
    }

    /// 卷积权重重排成 `[kh, kw, o, c]`（隐式卷积用）。
    pub(crate) fn weight_kernel_first(&self, l: &Conv2d) -> DevPtr {
        let w = &l.weight;
        let (o, c, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
        self.weight_keyed((w.data.as_ptr() as usize, w.data.len(), 1), || {
            let mut out = vec![0f32; w.data.len()];
            for ko in 0..kh * kw {
                for oc in 0..o {
                    for ic in 0..c {
                        out[(ko * o + oc) * c + ic] = w.data[(oc * c + ic) * kh * kw + ko];
                    }
                }
            }
            out
        })
    }

    fn weight_keyed(&self, key: WeightKey, make: impl FnOnce() -> Vec<f32>) -> DevPtr {
        if self.dry.is_some() {
            if !self.ctx.weights.borrow().contains_key(&key) {
                self.dry_weights.borrow_mut().insert(key, bytes(key.1));
            }
            return 0;
        }
        if !self.live() {
            return 0;
        }
        self.ctx.weight(key, make, &self.owner).unwrap_or_else(|e| {
            self.fail(e);
            0
        })
    }

    /// 上传一个样本（批大小必须是 1），有效宽度就是实际宽度。
    pub fn upload(&self, x: &Tensor) -> DevTensor<'c, 'g> {
        self.upload_raw(&x.data, x.shape.clone())
    }

    /// 上传单样本切片与形状（批大小必须是 1）。
    pub fn upload_raw(&self, data: &[f32], shape: Vec<usize>) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "upload 只用于批大小 1，拼批用 upload_batch");
        let width = *shape.last().expect("张量至少一维") as u32;
        // 序列 [T, C] 的有效长度是 T
        let width = if shape.len() == 2 {
            shape[0] as u32
        } else {
            width
        };
        let t = self.alloc(data.len(), shape, Rc::new(vec![width]));
        self.write(&t, data);
        t
    }

    /// 上传一段 `u32` 数据到显存池缓冲（如 token ID、DeformAttn 层表）。
    pub fn upload_u32_buf(&self, data: &[u32]) -> DevTensor<'c, 'g> {
        let t = self.alloc(
            data.len(),
            vec![data.len()],
            Rc::new(vec![data.len() as u32]),
        );
        if let (true, Some(b)) = (self.live(), t.buf.as_ref()) {
            self.check(b.write_u32_prefix(data));
        }
        t
    }

    /// 不带数据的张量（试算时当输入用）；有效宽度取最后一维。
    pub fn placeholder(&self, shape: Vec<usize>) -> DevTensor<'c, 'g> {
        let width = *shape.last().expect("张量至少一维") as u32;
        self.alloc(
            self.n * shape.iter().product::<usize>(),
            shape,
            Rc::new(vec![width; self.n]),
        )
    }

    /// 预分配公式解码器 KV 缓存 `[max_len, d_model]`（由显存池复用）。
    pub fn alloc_kv(&self, max_len: usize, d_model: usize) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "KV 缓存仅支持单样本执行器");
        self.alloc(
            max_len * d_model,
            vec![max_len, d_model],
            Rc::new(vec![max_len as u32]),
        )
    }

    /// 上传一批 `[C, H, w_i]`（C、H 相同），右边补 0 到最宽的宽度，并记下各样本的有效宽度。
    pub fn upload_batch(&self, xs: &[&Tensor]) -> DevTensor<'c, 'g> {
        assert_eq!(xs.len(), self.n, "样本数和批大小不同");
        let (c, h, _) = xs[0].chw();
        let widths: Vec<u32> = xs.iter().map(|x| x.chw().2 as u32).collect();
        let wmax = *widths.iter().max().expect("空批") as usize;
        let t = self.alloc(
            self.n * c * h * wmax,
            vec![c, h, wmax],
            Rc::new(widths.clone()),
        );
        if self.live() {
            let mut host = vec![0f32; self.n * c * h * wmax];
            for (z, (x, &w)) in xs.iter().zip(&widths).enumerate() {
                assert_eq!(x.chw().0, c, "同一批的通道数不同");
                assert_eq!(x.chw().1, h, "同一批的高度不同");
                let (w, base) = (w as usize, z * c * h * wmax);
                for r in 0..c * h {
                    let src = &x.data[r * w..(r + 1) * w];
                    host[base + r * wmax..base + r * wmax + w].copy_from_slice(src);
                }
            }
            self.write(&t, &host);
        }
        t
    }

    fn write(&self, t: &DevTensor<'_, 'g>, data: &[f32]) {
        if let (true, Some(b)) = (self.live(), t.buf.as_ref()) {
            self.check(b.write_prefix(data));
        }
    }

    /// 下载整个批量张量（行优先，含补边）；出错或试算时返回错误或空。
    pub fn download(&self, t: &DevTensor<'_, 'g>) -> Result<Vec<f32>, String> {
        self.finish()?;
        let mut v = vec![0f32; self.n * t.shape.iter().product::<usize>()];
        if let Some(b) = t.buf.as_ref() {
            b.read_prefix(&mut v)?;
        }
        Ok(v)
    }

    /// 单样本下载成 [`Tensor`]。
    pub fn download_tensor(&self, t: &DevTensor<'_, 'g>) -> Result<Tensor, String> {
        assert_eq!(self.n, 1, "download_tensor 仅用于批大小 1");
        Ok(Tensor::new(t.shape.clone(), self.download(t)?))
    }

    /// 一维内核：`total` 个工作项，每块 256 线程。
    pub(crate) fn d1(&self, f: Handle, total: usize, args: Args) {
        if self.live() {
            self.check(
                self.ctx
                    .gpu
                    .launch(f, (blocks_1d(total), 1, 1), (BLOCK_1D, 1, 1), args),
            );
        }
    }

    /// 块级行内核：每行 1 块，每块 `block_x` 线程。
    pub(crate) fn row_blk(&self, f: Handle, rows: usize, block_x: u32, args: Args) {
        if self.live() && rows > 0 {
            let gx = match u32::try_from(rows) {
                Ok(g) => g,
                Err(e) => {
                    self.fail(e.to_string());
                    return;
                }
            };
            self.check(self.ctx.gpu.launch(f, (gx, 1, 1), (block_x, 1, 1), args));
        }
    }

    /// 显存内复制张量（不回主机）。
    pub fn clone_dev(&self, x: &DevTensor<'c, 'g>) -> DevTensor<'c, 'g> {
        let len = self.n * x.shape.iter().product::<usize>();
        let out = self.alloc(len, x.shape.clone(), x.widths.clone());
        let args = Args::default()
            .raw_ptr(x.ptr())
            .raw_ptr(out.ptr())
            .u32(len)
            .u32(len)
            .u32(len);
        self.d1(self.ctx.gpu.k.copy_part, len, args);
        out
    }

    /// 从 `[T, D]` 中显存内切出第 `row` 行为 `[1, D]`。
    pub fn slice_row(&self, x: &DevTensor<'c, 'g>, row: usize) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "slice_row 仅支持批大小 1");
        assert_eq!(x.shape.len(), 2);
        let (t, d) = (x.shape[0], x.shape[1]);
        assert!(row < t, "row {row} 超出 {t}");
        let out = self.alloc(d, vec![1, d], Rc::new(vec![1]));
        let args = Args::default()
            .raw_ptr(x.ptr() + bytes(row * d))
            .raw_ptr(out.ptr())
            .u32(d)
            .u32(d)
            .u32(d);
        self.d1(self.ctx.gpu.k.copy_part, d, args);
        out
    }

    /// 按第 0 维拼接若干 `[S_i, C]` 序列为 `[sum(S_i), C]`（显存内完成）。
    pub fn concat_seq(&self, xs: &[&DevTensor<'c, 'g>]) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "concat_seq 仅支持批大小 1");
        let c = xs[0].shape[1];
        let total_rows: usize = xs.iter().map(|x| x.shape[0]).sum();
        let out = self.alloc(
            total_rows * c,
            vec![total_rows, c],
            Rc::new(vec![total_rows as u32]),
        );
        let mut at = 0usize;
        for x in xs {
            assert_eq!(x.shape.len(), 2);
            assert_eq!(x.shape[1], c);
            let len = x.shape[0] * c;
            let args = Args::default()
                .raw_ptr(x.ptr())
                .raw_ptr(out.ptr() + bytes(at))
                .u32(len)
                .u32(len)
                .u32(len);
            self.d1(self.ctx.gpu.k.copy_part, len, args);
            at += len;
        }
        out
    }

    /// 逐行缩放 `[S, C]`：`x[r, :] *= mask[r]`（`mask` 为 `[S]`）。
    pub fn scale_rows(&self, x: &mut DevTensor<'c, 'g>, mask: &DevTensor<'c, 'g>) {
        assert_eq!(self.n, 1, "scale_rows 仅支持批大小 1");
        assert_eq!(x.shape.len(), 2);
        let (s, c) = (x.shape[0], x.shape[1]);
        assert_eq!(mask.shape.iter().product::<usize>(), s);
        let total = s * c;
        let args = Args::default()
            .raw_ptr(x.ptr())
            .raw_ptr(mask.ptr())
            .u32(c)
            .u32(total);
        self.d1(self.ctx.gpu.k.scale_ch, total, args);
    }

    /// 零开销重塑形状（元素总数不变）。
    pub fn reshape_dev(&self, x: &mut DevTensor<'c, 'g>, new_shape: Vec<usize>) {
        let old_n: usize = x.shape.iter().product();
        let new_n: usize = new_shape.iter().product();
        assert_eq!(old_n, new_n, "reshape 元素数不符: {old_n} vs {new_n}");
        x.shape = new_shape;
    }

    /// 显存内矩阵乘：`a[M, K] · b[K, N]` → `[M, N]`（单样本）。
    pub fn matmul_dev(&self, a: &DevTensor<'c, 'g>, b: &DevTensor<'c, 'g>) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "matmul_dev 仅支持批大小 1");
        assert_eq!(a.shape.len(), 2);
        assert_eq!(b.shape.len(), 2);
        let (m, k) = (a.shape[0], a.shape[1]);
        let (kb, n) = (b.shape[0], b.shape[1]);
        assert_eq!(k, kb, "matmul_dev 内维不同");
        let out = self.alloc(m * n, vec![m, n], Rc::new(vec![m as u32]));
        if self.live() {
            self.check(self.ctx.gpu.sgemm_raw(
                a.ptr(),
                b.ptr(),
                out.ptr(),
                (m, n, k),
                1,
                (0, 0, 0),
            ));
        }
        out
    }

    /// 显存内逐行就地 Softmax（无掩码，按 `[rows, cols]` 处理）。
    pub fn softmax_rows_dev(&self, x: &mut DevTensor<'c, 'g>, rows: usize, cols: usize) {
        let args = Args::default()
            .raw_ptr(x.ptr())
            .raw_ptr(0)
            .f32(1.0)
            .u32(cols)
            .u32(1)
            .u32(rows);
        self.row_blk(self.ctx.gpu.k.attn_softmax, rows, BLOCK_ROW_128, args);
    }

    /// 显存内多尺度可变形注意力双线性采样（`PPDocLayoutV3MultiscaleDeformableAttention`）。
    #[allow(clippy::too_many_arguments)]
    pub fn deform_attn_dev(
        &self,
        value: &DevTensor<'c, 'g>,
        offsets: &DevTensor<'c, 'g>,
        weights: &DevTensor<'c, 'g>,
        refs: &DevTensor<'c, 'g>,
        levels: &DevTensor<'c, 'g>,
        q: usize,
        c: usize,
        heads: usize,
        nl: usize,
        points: usize,
    ) -> DevTensor<'c, 'g> {
        let out = self.alloc(q * c, vec![q, c], Rc::new(vec![q as u32]));
        let args = Args::default()
            .raw_ptr(value.ptr())
            .raw_ptr(offsets.ptr())
            .raw_ptr(weights.ptr())
            .raw_ptr(refs.ptr())
            .raw_ptr(levels.ptr())
            .raw_ptr(out.ptr())
            .u32(q)
            .u32(c)
            .u32(heads)
            .u32(nl)
            .u32(points);
        self.d1(self.ctx.gpu.k.deform_attn_sample, q * c, args);
        out
    }

    /// 显存内公式解码器词向量 + 位置向量查表与缩放（原生支持 BF16 / F32 词表）。
    pub fn embed_lookup_dev(
        &self,
        tokens: &[u32],
        emb_tok: &RawTensor,
        emb_pos: &RawTensor,
        scale: f32,
        pos_start: usize,
    ) -> DevTensor<'c, 'g> {
        assert_eq!(self.n, 1, "embed_lookup_dev 仅支持批大小 1");
        let d_model = emb_tok.shape[1];
        let t = tokens.len();
        let total = t * d_model;
        let tok_dev = self.upload_u32_buf(tokens);
        let out = self.alloc(total, vec![t, d_model], Rc::new(vec![t as u32]));
        let (tok_ptr, tok_bf16) = self.weight_raw(emb_tok);
        let (pos_ptr, pos_bf16) = self.weight_raw(emb_pos);
        let (k_fn, tp, pp) = if tok_bf16 && pos_bf16 {
            (self.ctx.gpu.k.embed_lookup_bf16, tok_ptr, pos_ptr)
        } else if !tok_bf16 && !pos_bf16 {
            (self.ctx.gpu.k.embed_lookup_f32, tok_ptr, pos_ptr)
        } else {
            (
                self.ctx.gpu.k.embed_lookup_f32,
                self.weight_raw_as_f32(emb_tok),
                self.weight_raw_as_f32(emb_pos),
            )
        };
        let args = Args::default()
            .raw_ptr(tok_dev.ptr())
            .raw_ptr(tp)
            .raw_ptr(pp)
            .raw_ptr(out.ptr())
            .f32(scale)
            .u32(pos_start)
            .u32(d_model)
            .u32(total);
        self.d1(k_fn, total, args);
        out
    }

    /// 显存内将新算出的 `[T, D]` K、V 零拷贝追加到 KV 缓存的 `past` 位置。
    pub fn kv_append_dev(
        &self,
        k_new: &DevTensor<'c, 'g>,
        v_new: &DevTensor<'c, 'g>,
        k_cache: &mut DevTensor<'c, 'g>,
        v_cache: &mut DevTensor<'c, 'g>,
        past: usize,
    ) {
        let (t, d) = (k_new.shape[0], k_new.shape[1]);
        let n = t * d;
        let args = Args::default()
            .raw_ptr(k_new.ptr())
            .raw_ptr(v_new.ptr())
            .raw_ptr(k_cache.ptr())
            .raw_ptr(v_cache.ptr())
            .u32(past * d)
            .u32(n);
        self.d1(self.ctx.gpu.k.kv_append, n, args);
    }

    /// 显存内融合在线 Flash-style 解码器多头注意力（支持因果自注意力与交叉注意力，零 `[T, S]` 中间缓冲）。
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_attn_dev(
        &self,
        q: &DevTensor<'c, 'g>,
        k: &DevTensor<'c, 'g>,
        v: &DevTensor<'c, 'g>,
        heads: usize,
        kv_len: usize,
        past: usize,
        is_causal: bool,
    ) -> DevTensor<'c, 'g> {
        let (t, d_model) = (q.shape[0], q.shape[1]);
        let hd = d_model / heads;
        assert!(hd <= 128, "decoder_attn 仅支持 head_dim <= 128，实际 {hd}");
        let scale = (hd as f32).sqrt().recip();
        let out = self.alloc(t * d_model, vec![t, d_model], Rc::new(vec![t as u32]));
        let args = Args::default()
            .raw_ptr(q.ptr())
            .raw_ptr(k.ptr())
            .raw_ptr(v.ptr())
            .raw_ptr(out.ptr())
            .f32(scale)
            .u32(d_model)
            .u32(heads)
            .u32(hd)
            .u32(kv_len)
            .u32(past)
            .u32(is_causal as usize);
        self.row_blk(self.ctx.gpu.k.decoder_attn, t * heads, BLOCK_ROW_128, args);
        out
    }

    /// 显存内逐行求 argmax，只回传 `T` 个 `u32`（`<= 20 B`）；若任意行含 NaN/Inf 则返回错误。
    pub fn argmax_rows_dev(&self, logits: &DevTensor<'c, 'g>) -> Result<Vec<u32>, String> {
        let (rows, vocab) = (logits.shape[0], logits.shape[1]);
        let out = self.alloc(rows, vec![rows], Rc::new(vec![rows as u32]));
        let args = Args::default()
            .raw_ptr(logits.ptr())
            .raw_ptr(out.ptr())
            .u32(vocab)
            .u32(rows);
        self.row_blk(self.ctx.gpu.k.argmax_rows, rows, BLOCK_ROW_256, args);
        if let Some(e) = self.err.borrow().as_ref() {
            return Err(e.clone());
        }
        let mut host = vec![0u32; rows];
        if let Some(b) = out.buf.as_ref() {
            b.read_u32_prefix(&mut host)?;
        }
        if host.contains(&u32::MAX) {
            return Err("NaN or infinity in the logits".into());
        }
        Ok(host)
    }

    /// 各样本有效宽度的设备地址。
    pub(crate) fn widths_ptr(&self, w: &[u32]) -> DevPtr {
        if !self.live() {
            return 0;
        }
        if let Some(b) = self.masks.borrow().get(w) {
            return b.ptr();
        }
        let bits: Vec<f32> = w.iter().map(|&v| f32::from_bits(v)).collect();
        match self.ctx.upload_or_trim(&bits) {
            Ok(b) => {
                let p = b.ptr();
                self.masks.borrow_mut().insert(w.to_vec(), b);
                p
            }
            Err(e) => {
                self.fail(e);
                0
            }
        }
    }

    /// 把有效宽度以外的列清零（`x` 是 `[C, H, W]`）。各样本一样宽时什么也不做。
    pub(crate) fn mask(&self, x: &DevTensor<'_, 'g>) {
        let (c, h, w) = (x.shape[0], x.shape[1], x.shape[2]);
        if x.widths.iter().all(|&v| v as usize == w) {
            return;
        }
        let per = c * h * w;
        let args = Args::default()
            .raw_ptr(x.ptr())
            .raw_ptr(self.widths_ptr(&x.widths))
            .u32(per)
            .u32(w)
            .u32(self.n * per);
        self.d1(self.ctx.gpu.k.zero_cols, self.n * per, args);
    }
}
