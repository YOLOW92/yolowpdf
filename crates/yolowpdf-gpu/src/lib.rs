//! NVIDIA GPU 推理后端：给 `yolowpdf-infer` 的重算子（矩阵乘、卷积、激活）提供同语义的 GPU 版本。
//!
//! - 不依赖 CUDA 工具链：运行时 `dlopen("libcuda.so.1")` 调驱动 API（见 `driver.rs`）；
//! - 内核是仓库里 `kernels/` 用 nightly 的 nvptx 目标编出的 PTX，`include_str!` 嵌进来，由驱动 JIT。
//!   有两份：sm_70 原版给算力 ≥ 7.0 的卡，`.target` 改成 sm_61 的一份给 Pascal（6.1、6.2）；
//! - 没有驱动、没有 N 卡、算力不够时 [`Gpu::open`] 返回错误，调用方退回 CPU。
//!
//! 结果与 `yolowpdf_infer::ops` 的 CPU 实现只差浮点舍入（累加顺序不同、GPU 用 FMA）。
//!
//! ```no_run
//! let gpu = yolowpdf_gpu::Gpu::open()?;
//! let a = yolowpdf_infer::Tensor::new(vec![2, 3], vec![1.0; 6]);
//! let b = yolowpdf_infer::Tensor::new(vec![3, 4], vec![1.0; 12]);
//! let c = gpu.matmul(&a, &b)?; // [2, 4]，行优先
//! assert_eq!(c, vec![3.0; 8]);
//! # Ok::<(), String>(())
//! ```

mod backend;
mod buffer;
mod driver;
mod exec;
mod exec_ops;
mod ops;
mod pool;
mod worker;

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::null_mut;

pub use backend::{Costs, GpuBackend};
pub use buffer::{DeviceBuffer, Timer};
pub use exec::{BatchExec, Ctx, DevTensor, Owner};
pub use ops::ConvShape;
pub use pool::{OOM_TAG, is_oom};
pub use worker::{SharedWorker, WaitError, Worker};

use driver::{
    ATTR_CC_MAJOR, ATTR_CC_MINOR, ATTR_SM_COUNT, Driver, Handle, JIT_ERROR_LOG_BUFFER,
    JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
};

/// sm_80 原版 PTX（算力 ≥ 8.0：Ampere RTX 30 / Ada RTX 40 / Hopper / Blackwell RTX 50，含 BF16 Tensor Core 与 shfl.sync）。
const PTX_SM80: &str = concat!(include_str!("../ptx/kernels_sm80.ptx"), "\0");
/// sm_70 原版 PTX（算力 7.0–7.5：Volta / Turing RTX 20 / T4，含 shfl.sync）。
const PTX_SM70: &str = concat!(include_str!("../ptx/kernels_sm70.ptx"), "\0");
/// sm_61 版 PTX（算力 6.1、6.2：Pascal GTX 10，纯共享内存归约）。
const PTX_SM61: &str = concat!(include_str!("../ptx/kernels_sm61.ptx"), "\0");

/// 内核函数句柄，名字与 `kernels/src` 里的 `#[no_mangle]` 函数一一对应。
pub(crate) struct Kernels {
    pub sgemm: Handle,
    pub sgemm_64x128: Handle,
    pub sgemm_nt_bf16: Handle,
    pub sgemm_nt_f32: Handle,
    pub sgemm_nt_64x128_bf16: Handle,
    pub sgemm_nt_64x128_f32: Handle,
    pub gemv_nt_bf16: Handle,
    pub gemv_nt_f32: Handle,
    /// 仅 sm_80+（RTX 30/40/50 & A100/L4/H100/B200）模块提供：原生 BF16 Tensor Core MMA。
    pub mma_nt_bf16: Option<Handle>,
    pub im2col: Handle,
    pub depthwise: Handle,
    pub add_bias: Handle,
    pub relu: Handle,
    pub silu: Handle,
    pub gelu: Handle,
    pub hardsigmoid: Handle,
    pub sigmoid: Handle,
    pub se_gate: Handle,
    pub zero_cols: Handle,
    pub pad_rb: Handle,
    pub pool_max: Handle,
    pub pool_avg: Handle,
    pub global_avg: Handle,
    pub scale_ch: Handle,
    pub add2: Handle,
    pub copy_part: Handle,
    pub interp_nearest: Handle,
    pub resize_bilinear: Handle,
    pub chw_to_seq: Handle,
    pub seq_to_chw: Handle,
    pub conv_transpose: Handle,
    pub layer_norm: Handle,
    pub attn_split: Handle,
    pub attn_qkv_split: Handle,
    pub attn_softmax: Handle,
    pub attn_merge: Handle,
    pub ctc_digest: Handle,
    pub argmax_rows: Handle,
    pub pad_all: Handle,
    pub crop_cols: Handle,
    pub sam_win_partition: Handle,
    pub sam_win_unpartition: Handle,
    pub sam_rel_pos_softmax: Handle,
    pub embed_lookup_bf16: Handle,
    pub embed_lookup_f32: Handle,
    pub kv_append: Handle,
    pub decoder_attn: Handle,
    pub deform_attn_sample: Handle,
}

/// 一块 N 卡上的上下文、载好的内核模块和函数表。所有方法取 `&self`，可以跨线程共享。
pub struct Gpu {
    drv: Driver,
    dev: c_int,
    index: usize,
    ctx: Handle,
    module: Handle,
    k: Kernels,
    name: String,
    cc: (i32, i32),
    sm_count: usize,
    use_tc_bf16: bool,
    ptx: &'static Ptx,
}

// SAFETY: 驱动 API 是线程安全的；上下文是设备的主上下文，每个入口先在当前线程设为当前上下文
// （`bind`），句柄本身只是驱动内部对象的不透明指针，不在 Rust 侧读写。
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// 本机可见的 N 卡数量；没有驱动或驱动初始化失败时为 0。用来区分“没有 GPU”（该退回 CPU）和
/// “有 GPU 但 [`Gpu::open`] 失败”（PTX、驱动出了问题，应当报出来）。
pub fn device_count() -> usize {
    let Ok(drv) = Driver::load() else { return 0 };
    let mut count = 0;
    if unsafe { (drv.init)(0) } != 0 || unsafe { (drv.device_get_count)(&mut count) } != 0 {
        return 0;
    }
    count.max(0) as usize
}

/// 一块 N 卡的情况（给 doctor 和模型选择用）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// 设备序号（`cuda:N` 的 N）。
    pub index: usize,
    /// 设备名，例如 “NVIDIA GeForce GTX 1070”。
    pub name: String,
    /// 算力 (主, 次)，例如 (6, 1)。
    pub compute_capability: (i32, i32),
    /// 显存总量（字节）。
    pub memory_total: u64,
    /// 查询时的空闲显存（字节）。
    pub memory_free: u64,
    /// 真实驱动版本（来自 NVML，例如 “550.54.14”）；没有 NVML 时为 None。
    pub driver_version: Option<String>,
    /// 驱动支持的 CUDA API 版本 (主, 次)，例如 (12, 4)。
    pub cuda_version: (i32, i32),
    /// 选中的 PTX 版本：“sm_61” 或 “sm_70”。
    pub ptx: &'static str,
}

/// `PAGESIFT_GPU=off` 时返回原因字符串：这时 [`Gpu::open`]、[`Gpu::open_index`]、[`probe`] 都报错，
/// 调用方照常退回 CPU。
pub fn disabled_by_env() -> Option<String> {
    let v = std::env::var("PAGESIFT_GPU").ok()?;
    v.eq_ignore_ascii_case("off")
        .then(|| "GPU disabled by PAGESIFT_GPU=off".to_owned())
}

/// 驱动里挑出的一个设备：已 `cuInit`，序号也核对过。
struct Picked {
    drv: Driver,
    dev: c_int,
    cc: (i32, i32),
    sm_count: usize,
    ptx: &'static Ptx,
    name: String,
}

/// 载入驱动并取出第 `index` 块卡；不碰上下文。
fn pick(index: usize) -> Result<Picked, String> {
    if let Some(why) = disabled_by_env() {
        return Err(why);
    }
    let drv = Driver::load()?;
    drv.check(unsafe { (drv.init)(0) }, "cuInit")?;
    let mut count = 0;
    drv.check(
        unsafe { (drv.device_get_count)(&mut count) },
        "cuDeviceGetCount",
    )?;
    if count == 0 {
        return Err("no NVIDIA GPU found".into());
    }
    if index >= count as usize {
        return Err(format!("no GPU {index}: this machine has {count}"));
    }
    let mut dev = 0;
    drv.check(
        unsafe { (drv.device_get)(&mut dev, index as c_int) },
        "cuDeviceGet",
    )?;
    let attr = |a| -> Result<i32, String> {
        let mut v = 0;
        drv.check(
            unsafe { (drv.device_get_attribute)(&mut v, a, dev) },
            "cuDeviceGetAttribute",
        )?;
        Ok(v)
    };
    let cc = (attr(ATTR_CC_MAJOR)?, attr(ATTR_CC_MINOR)?);
    let sm_count = attr(ATTR_SM_COUNT).unwrap_or(1).max(1) as usize;
    let ptx = select_ptx(cc)?;
    let name = device_name(&drv, dev);
    Ok(Picked {
        drv,
        dev,
        cc,
        sm_count,
        ptx,
        name,
    })
}

/// 取当前上下文所在设备的显存 (空闲, 总量)，字节。
fn memory_info(drv: &Driver) -> Result<(u64, u64), String> {
    let (mut free, mut total) = (0usize, 0usize);
    drv.check(
        unsafe { (drv.mem_get_info)(&mut free, &mut total) },
        "cuMemGetInfo",
    )?;
    Ok((free as u64, total as u64))
}

/// 汇总当前上下文所在设备的情况。
fn build_info(
    drv: &Driver,
    index: usize,
    name: &str,
    cc: (i32, i32),
    ptx: &Ptx,
) -> Result<GpuInfo, String> {
    let (memory_free, memory_total) = memory_info(drv)?;
    let mut v = 0;
    drv.check(
        unsafe { (drv.driver_get_version)(&mut v) },
        "cuDriverGetVersion",
    )?;
    // [协议] cuDriverGetVersion 的编码：主版本 × 1000 + 次版本 × 10
    let cuda_version = (v / 1000, (v % 1000) / 10);
    Ok(GpuInfo {
        index,
        name: name.to_owned(),
        compute_capability: cc,
        memory_total,
        memory_free,
        driver_version: driver::nvml_driver_version(),
        cuda_version,
        ptx: ptx.name,
    })
}

/// 查第 `index` 块 N 卡的情况，不载内核（不 JIT，比 [`Gpu::open_index`] 轻）。
/// 没有驱动、没有这块卡、算力不够或 `PAGESIFT_GPU=off` 时，错误就是可以给用户看的原因。
pub fn probe(index: usize) -> Result<GpuInfo, String> {
    let p = pick(index)?;
    let mut ctx = null_mut();
    p.drv.check(
        unsafe { (p.drv.primary_ctx_retain)(&mut ctx, p.dev) },
        "cuDevicePrimaryCtxRetain",
    )?;
    let r = p
        .drv
        .check(unsafe { (p.drv.ctx_set_current)(ctx) }, "cuCtxSetCurrent")
        .and_then(|()| build_info(&p.drv, index, &p.name, p.cc, p.ptx));
    unsafe { (p.drv.primary_ctx_release)(p.dev) };
    r
}

impl Gpu {
    /// 打开 0 号 N 卡，同 [`Gpu::open_index`]`(0)`。
    pub fn open() -> Result<Gpu, String> {
        Gpu::open_index(0)
    }

    /// 打开第 `index` 块 N 卡：载入驱动、取主上下文、按算力挑 PTX 并 JIT。
    /// 没有驱动、没有这块卡、算力低于 6.1、JIT 失败或 `PAGESIFT_GPU=off` 时返回错误（不 panic）。
    pub fn open_index(index: usize) -> Result<Gpu, String> {
        let Picked {
            drv,
            dev,
            cc,
            sm_count,
            ptx,
            name,
        } = pick(index)?;
        let mut ctx = null_mut();
        drv.check(
            unsafe { (drv.primary_ctx_retain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // 之后出错要释放主上下文：先拼出不带模块的半成品，交给 Drop 收尾
        let mut gpu = Gpu {
            drv,
            dev,
            index,
            ctx,
            module: null_mut(),
            k: Kernels::null(),
            name,
            cc,
            sm_count,
            use_tc_bf16: false,
            ptx,
        };
        gpu.bind()?;
        // 若驱动过旧不支持 sm_80 PTX（PTX 7.0+），自动退回 sm_70 模块（含 shfl.sync）
        match load_module(&gpu.drv, ptx.source) {
            Ok(m) => gpu.module = m,
            Err(_) if ptx.name == "sm_80" => {
                gpu.ptx = &SM70;
                gpu.module = load_module(&gpu.drv, SM70.source)?;
            }
            Err(e) => return Err(e),
        }
        gpu.k = Kernels::get(&gpu.drv, gpu.module, gpu.ptx.name == "sm_80")?;
        if gpu.k.mma_nt_bf16.is_some() && !mma_disabled_by_env() {
            gpu.use_tc_bf16 = gpu.verify_mma_bf16();
        }
        Ok(gpu)
    }

    /// 设备名，例如 “NVIDIA GeForce GTX 1070” 或 “NVIDIA GeForce RTX 4090”。
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 算力 (主, 次)，例如 (6, 1) 或 (8, 9)。
    pub fn compute_capability(&self) -> (i32, i32) {
        self.cc
    }

    /// 流多处理器（SM）数量，供动态瓦片与网格调度适配各代 GTX / RTX / 数据中心显卡。
    pub fn sm_count(&self) -> usize {
        self.sm_count
    }

    /// 是否已通过启动自检并启用硬件 BF16 Tensor Core（`sm_80+`：RTX 30/40/50 & A100/L4/H100/B200）。
    pub fn has_tensor_core_bf16(&self) -> bool {
        self.use_tc_bf16
    }

    /// 现在的空闲显存（字节）。
    pub fn memory_free(&self) -> Result<u64, String> {
        self.bind()?;
        Ok(memory_info(&self.drv)?.0)
    }

    /// 型号、算力、显存总量和空闲量、驱动版本、选中的 PTX 版本。
    pub fn info(&self) -> Result<GpuInfo, String> {
        self.bind()?;
        build_info(&self.drv, self.index, &self.name, self.cc, self.ptx)
    }

    /// 等设备上已提交的工作全部完成。
    pub fn synchronize(&self) -> Result<(), String> {
        self.bind()?;
        self.drv
            .check(unsafe { (self.drv.ctx_synchronize)() }, "cuCtxSynchronize")
    }

    /// 把本设备的主上下文设为当前线程的当前上下文。每个公开入口先调它。
    pub(crate) fn bind(&self) -> Result<(), String> {
        self.drv.check(
            unsafe { (self.drv.ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }
}

fn mma_disabled_by_env() -> bool {
    for key in ["YOLOWPDF_GPU_MMA", "PAGESIFT_GPU_MMA"] {
        if std::env::var(key)
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("off") || v == "0")
        {
            return true;
        }
    }
    false
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // 出错也只能忽略：Drop 里没有地方报
        let _ = self.bind();
        if !self.module.is_null() {
            unsafe { (self.drv.module_unload)(self.module) };
        }
        unsafe { (self.drv.primary_ctx_release)(self.dev) };
    }
}

/// 一份嵌入的 PTX。
struct Ptx {
    name: &'static str,
    source: &'static str,
}

static SM80: Ptx = Ptx {
    name: "sm_80",
    source: PTX_SM80,
};
static SM70: Ptx = Ptx {
    name: "sm_70",
    source: PTX_SM70,
};
static SM61: Ptx = Ptx {
    name: "sm_61",
    source: PTX_SM61,
};

/// 按算力挑 PTX：
/// - ≥ 8.0（Ampere RTX 30 / Ada RTX 40 / Hopper H100 / Blackwell RTX 50 & B200）→ `sm_80`（含 BF16 Tensor Core + shfl.sync）
/// - 7.0–7.5（Volta V100 / Turing RTX 20 / T4）→ `sm_70`（含 shfl.sync）
/// - 6.1–6.2（Pascal GTX 10）→ `sm_61`（纯共享内存归约）
fn select_ptx(cc: (i32, i32)) -> Result<&'static Ptx, String> {
    match cc {
        (major, _) if major >= 8 => Ok(&SM80),
        (7, _) => Ok(&SM70),
        (6, minor) if minor >= 1 => Ok(&SM61),
        (major, minor) => Err(format!(
            "GPU compute capability {major}.{minor} is too old, need at least 6.1 (Pascal)"
        )),
    }
}

fn device_name(drv: &Driver, dev: c_int) -> String {
    let mut buf = [0 as c_char; 256]; // [策略] 设备名缓冲，驱动给的名字远短于此
    let r = unsafe { (drv.device_get_name)(buf.as_mut_ptr(), buf.len() as c_int, dev) };
    if r != 0 {
        return "unknown NVIDIA GPU".into();
    }
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// JIT 载入 PTX；失败时把驱动的 JIT 错误日志带进错误信息。
fn load_module(drv: &Driver, ptx: &str) -> Result<Handle, String> {
    let mut log = vec![0u8; 16 * 1024]; // [策略] JIT 错误日志缓冲，16 KiB 足够容下几十行报错
    let mut opts = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
    // 驱动约定：选项值按指针宽度传，缓冲大小也塞在指针里
    let mut vals = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
    let mut module = null_mut();
    let r = unsafe {
        (drv.module_load_data_ex)(
            &mut module,
            ptx.as_ptr() as *const c_void,
            opts.len() as u32,
            opts.as_mut_ptr(),
            vals.as_mut_ptr(),
        )
    };
    if let Err(e) = drv.check(r, "cuModuleLoadDataEx") {
        let text = CStr::from_bytes_until_nul(&log)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(format!("{e}; JIT log: {}", text.trim()));
    }
    Ok(module)
}

impl Kernels {
    fn null() -> Kernels {
        let n = null_mut();
        Kernels {
            sgemm: n,
            sgemm_64x128: n,
            sgemm_nt_bf16: n,
            sgemm_nt_f32: n,
            sgemm_nt_64x128_bf16: n,
            sgemm_nt_64x128_f32: n,
            gemv_nt_bf16: n,
            gemv_nt_f32: n,
            mma_nt_bf16: None,
            im2col: n,
            depthwise: n,
            add_bias: n,
            relu: n,
            silu: n,
            gelu: n,
            hardsigmoid: n,
            sigmoid: n,
            se_gate: n,
            zero_cols: n,
            pad_rb: n,
            pool_max: n,
            pool_avg: n,
            global_avg: n,
            scale_ch: n,
            add2: n,
            copy_part: n,
            interp_nearest: n,
            resize_bilinear: n,
            chw_to_seq: n,
            seq_to_chw: n,
            conv_transpose: n,
            layer_norm: n,
            attn_split: n,
            attn_qkv_split: n,
            attn_softmax: n,
            attn_merge: n,
            ctc_digest: n,
            argmax_rows: n,
            pad_all: n,
            crop_cols: n,
            sam_win_partition: n,
            sam_win_unpartition: n,
            sam_rel_pos_softmax: n,
            embed_lookup_bf16: n,
            embed_lookup_f32: n,
            kv_append: n,
            decoder_attn: n,
            deform_attn_sample: n,
        }
    }

    fn get(drv: &Driver, module: Handle, has_sm80: bool) -> Result<Kernels, String> {
        let f = |name: &CStr| -> Result<Handle, String> {
            let mut h = null_mut();
            let what = format!("cuModuleGetFunction({})", name.to_string_lossy());
            drv.check(
                unsafe { (drv.module_get_function)(&mut h, module, name.as_ptr()) },
                &what,
            )?;
            Ok(h)
        };
        Ok(Kernels {
            sgemm: f(c"sgemm")?,
            sgemm_64x128: f(c"sgemm_64x128")?,
            sgemm_nt_bf16: f(c"sgemm_nt_bf16")?,
            sgemm_nt_f32: f(c"sgemm_nt_f32")?,
            sgemm_nt_64x128_bf16: f(c"sgemm_nt_64x128_bf16")?,
            sgemm_nt_64x128_f32: f(c"sgemm_nt_64x128_f32")?,
            gemv_nt_bf16: f(c"gemv_nt_bf16")?,
            gemv_nt_f32: f(c"gemv_nt_f32")?,
            mma_nt_bf16: if has_sm80 {
                f(c"mma_nt_bf16").ok()
            } else {
                None
            },
            im2col: f(c"im2col")?,
            depthwise: f(c"depthwise")?,
            add_bias: f(c"add_bias")?,
            relu: f(c"relu")?,
            silu: f(c"silu")?,
            gelu: f(c"gelu")?,
            hardsigmoid: f(c"hardsigmoid")?,
            sigmoid: f(c"sigmoid")?,
            se_gate: f(c"se_gate")?,
            zero_cols: f(c"zero_cols")?,
            pad_rb: f(c"pad_rb")?,
            pool_max: f(c"pool_max")?,
            pool_avg: f(c"pool_avg")?,
            global_avg: f(c"global_avg")?,
            scale_ch: f(c"scale_ch")?,
            add2: f(c"add2")?,
            copy_part: f(c"copy_part")?,
            interp_nearest: f(c"interp_nearest")?,
            resize_bilinear: f(c"resize_bilinear")?,
            chw_to_seq: f(c"chw_to_seq")?,
            seq_to_chw: f(c"seq_to_chw")?,
            conv_transpose: f(c"conv_transpose")?,
            layer_norm: f(c"layer_norm")?,
            attn_split: f(c"attn_split")?,
            attn_qkv_split: f(c"attn_qkv_split")?,
            attn_softmax: f(c"attn_softmax")?,
            attn_merge: f(c"attn_merge")?,
            ctc_digest: f(c"ctc_digest")?,
            argmax_rows: f(c"argmax_rows")?,
            pad_all: f(c"pad_all")?,
            crop_cols: f(c"crop_cols")?,
            sam_win_partition: f(c"sam_win_partition")?,
            sam_win_unpartition: f(c"sam_win_unpartition")?,
            sam_rel_pos_softmax: f(c"sam_rel_pos_softmax")?,
            embed_lookup_bf16: f(c"embed_lookup_bf16")?,
            embed_lookup_f32: f(c"embed_lookup_f32")?,
            kv_append: f(c"kv_append")?,
            decoder_attn: f(c"decoder_attn")?,
            deform_attn_sample: f(c"deform_attn_sample")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PTX 编译失败要返回错误并带 JIT 日志（调用方据此退回 CPU），不能 panic。没有驱动时跳过。
    #[test]
    fn bad_ptx_is_an_error() {
        let Ok(g) = Gpu::open() else { return };
        let e = load_module(&g.drv, "this is not ptx\0").err().unwrap();
        assert!(e.contains("cuModuleLoadDataEx"), "{e}");
    }

    #[test]
    fn ptx_by_compute_capability() {
        let src = |cc| select_ptx(cc).map(|p| p.source);
        // Ampere / Ada / Hopper / Blackwell (RTX 30/40/50 & A100/H100/B200)
        for cc in [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)] {
            assert!(src(cc).unwrap().contains("\n.target sm_80\n"), "{cc:?}");
            assert_eq!(select_ptx(cc).unwrap().name, "sm_80", "{cc:?}");
        }
        // Volta & Turing (V100 / RTX 20 / T4)
        for cc in [(7, 0), (7, 2), (7, 5)] {
            assert!(src(cc).unwrap().contains("\n.target sm_70\n"), "{cc:?}");
            assert_eq!(select_ptx(cc).unwrap().name, "sm_70", "{cc:?}");
        }
        // Pascal (GTX 10)
        for cc in [(6, 1), (6, 2)] {
            assert!(src(cc).unwrap().contains("\n.target sm_61\n"), "{cc:?}");
            assert_eq!(select_ptx(cc).unwrap().name, "sm_61", "{cc:?}");
        }
        assert!(src((6, 0)).is_err());
        assert!(src((5, 2)).is_err());
        assert!(
            PTX_SM61.is_ascii() && PTX_SM70.is_ascii() && PTX_SM80.is_ascii(),
            "ptxas 只收 ASCII"
        );
        assert!(PTX_SM61.ends_with('\0') && PTX_SM70.ends_with('\0') && PTX_SM80.ends_with('\0'));
    }
}
