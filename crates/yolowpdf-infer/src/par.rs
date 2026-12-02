//! 持久化多线程工作池：采用每工作线程独立 64 字节缓存行槽位 + Karlin (1994) 滑雪租赁式
//! spin-then-park + `SeqCst` Dekker 握手，热路径零互斥锁/零系统调用（<1 µs 唤醒），
//! 严格杜绝丢失唤醒与跨代 ABA 竞态；嵌套或并发抢占时无死锁回退到 `std::thread::scope` 或本线程。

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::Scope;

/// [推导] 持久化池热路径唤醒 <1 µs，单核 AVX2 乘加约 50 G 次/秒，2¹⁷ ≈ 131 K 次约 2.6 µs，
/// 使解码器小 M 矩阵乘与 LayerNorm 也能有效扩展到多核。
const MIN_WORK_PER_THREAD: usize = 1 << 17;

/// [策略] Karlin 滑雪租赁自旋次数：连续 Transformer 层之间热路径零 syscall，空闲后休眠不耗电。
const SPIN_LIMIT: usize = 600;

thread_local! {
    static IN_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// 机器可用的线程数（`available_parallelism`，取不到时按 1）。
pub(crate) fn max_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// 工作量 `work`（约等于乘加次数）、最多能分成 `items` 份时该开几个线程（含当前线程）。
pub(crate) fn threads_for(work: usize, items: usize) -> usize {
    (work / MIN_WORK_PER_THREAD)
        .clamp(1, max_threads())
        .min(items.max(1))
}

/// 跨线程传可写指针。调用方保证各线程写的位置互不重叠，且指针在并行块结束前有效。
#[derive(Clone, Copy)]
pub(crate) struct SyncPtr(*mut f32);

// SAFETY: 写入互不重叠且生命周期受调用方并行栅栏保护。
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    pub(crate) fn new(p: *mut f32) -> SyncPtr {
        SyncPtr(p)
    }

    #[inline(always)]
    pub(crate) fn get(self) -> *mut f32 {
        self.0
    }
}

/// 跨线程任务描述：类型擦除的 `(ctx, fn)`，仅在单次 `try_run` 栅栏期间存活。
struct JobSpec {
    ctx: *const (),
    run: unsafe fn(*const ()),
}

// SAFETY: 仅在调用线程与工作线程同步栅栏内访问，所有闭包均满足 `Sync`。
unsafe impl Sync for JobSpec {}

#[repr(align(64))]
struct WorkerSlot {
    epoch: AtomicUsize,
    sleeping: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

struct PersistentPool {
    slots: Vec<WorkerSlot>,
    busy: AtomicBool,
    job: AtomicPtr<JobSpec>,
    remaining: AlignedAtomicUsize,
    panic_slot: Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
}

impl PersistentPool {
    fn global() -> &'static PersistentPool {
        static POOL: OnceLock<&'static PersistentPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let workers = max_threads().saturating_sub(1);
            let slots: Vec<WorkerSlot> = (0..workers)
                .map(|_| WorkerSlot {
                    epoch: AtomicUsize::new(0),
                    sleeping: AtomicBool::new(false),
                    mu: Mutex::new(()),
                    cv: Condvar::new(),
                })
                .collect();
            let pool: &'static PersistentPool = Box::leak(Box::new(PersistentPool {
                slots,
                busy: AtomicBool::new(false),
                job: AtomicPtr::new(std::ptr::null_mut()),
                remaining: AlignedAtomicUsize(AtomicUsize::new(0)),
                panic_slot: Mutex::new(None),
            }));
            for wid in 0..workers {
                let _ = std::thread::Builder::new()
                    .name(format!("yolow-infer-{wid}"))
                    .spawn(move || pool.worker_loop(wid));
            }
            pool
        })
    }

    fn worker_loop(&'static self, wid: usize) {
        IN_POOL_WORKER.with(|f| f.set(true));
        let slot = &self.slots[wid];
        let mut seen = 0usize;
        loop {
            // 第一阶段：短自旋（热路径零锁零 syscall）
            let mut next = slot.epoch.load(Ordering::Acquire);
            if next == seen {
                for _ in 0..SPIN_LIMIT {
                    std::hint::spin_loop();
                    next = slot.epoch.load(Ordering::Acquire);
                    if next != seen {
                        break;
                    }
                }
            }
            // 第二阶段：SeqCst Dekker 握手后休眠，绝不丢唤醒
            if next == seen {
                let mut g = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.sleeping.store(true, Ordering::SeqCst);
                while slot.epoch.load(Ordering::SeqCst) == seen {
                    g = slot.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                slot.sleeping.store(false, Ordering::Release);
                next = slot.epoch.load(Ordering::Acquire);
            }
            seen = next;
            let spec_ptr = self.job.load(Ordering::Acquire);
            if !spec_ptr.is_null() {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: 调用线程在 `remaining == 0` 之前绝不释放 `spec_ptr` 指向的栈帧。
                    unsafe {
                        let spec = &*spec_ptr;
                        (spec.run)(spec.ctx);
                    }
                }));
                if let Err(payload) = res {
                    let mut ps = self.panic_slot.lock().unwrap_or_else(|e| e.into_inner());
                    ps.get_or_insert(payload);
                }
            }
            self.remaining.0.fetch_sub(1, Ordering::Release);
        }
    }

    fn try_run<F: Fn() + Sync>(&'static self, threads: usize, f: &F) -> bool {
        let need_workers = threads.saturating_sub(1).min(self.slots.len());
        if need_workers == 0 || IN_POOL_WORKER.with(Cell::get) {
            return false;
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }

        unsafe fn trampoline<F: Fn() + Sync>(ctx: *const ()) {
            // SAFETY: `ctx` 指向调用线程栈上的 `&F`，在栅栏结束前始终有效。
            unsafe { (&*(ctx as *const F))() };
        }

        let spec = JobSpec {
            ctx: (f as *const F) as *const (),
            run: trampoline::<F>,
        };

        struct Guard<'a> {
            pool: &'a PersistentPool,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                while self.pool.remaining.0.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
                self.pool.job.store(std::ptr::null_mut(), Ordering::Release);
                self.pool.busy.store(false, Ordering::Release);
            }
        }

        self.remaining.0.store(need_workers, Ordering::Release);
        self.job
            .store(&spec as *const JobSpec as *mut JobSpec, Ordering::Release);
        let _guard = Guard { pool: self };

        for slot in &self.slots[..need_workers] {
            slot.epoch.fetch_add(1, Ordering::SeqCst);
            if slot.sleeping.load(Ordering::SeqCst) {
                let _g = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.cv.notify_one();
            }
        }

        let caller_res = catch_unwind(AssertUnwindSafe(f));

        while self.remaining.0.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        let worker_panic = self
            .panic_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(_guard);

        if let Err(p) = caller_res {
            std::panic::resume_unwind(p);
        }
        if let Some(p) = worker_panic {
            std::panic::resume_unwind(p);
        }
        true
    }
}

/// 树状 fan-out 回退路径（仅当持久池被其他并发线程占用时触发）。
fn fan_out<'scope, F>(s: &'scope Scope<'scope, '_>, lo: usize, hi: usize, f: &'scope F)
where
    F: Fn() + Sync,
{
    let mut hi = hi;
    while hi - lo > 1 {
        let (mid, end) = (lo + (hi - lo) / 2, hi);
        s.spawn(move || fan_out(s, mid, end, f));
        hi = mid;
    }
    f();
}

/// 把 `0..items` 分给 `threads` 个线程动态领取（原子计数），每个线程先用 `init` 取自己的
/// 临时状态（如打包缓冲），再对领到的每一项调 `f`。`threads ≤ 1` 时在当前线程顺序做完。
pub(crate) fn for_each<S>(
    items: usize,
    threads: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) + Sync,
) {
    let threads = threads.min(items);
    if threads <= 1 {
        let mut s = init();
        for i in 0..items {
            f(&mut s, i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut s = init();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= items {
                break;
            }
            f(&mut s, i);
        }
    };
    if !PersistentPool::global().try_run(threads, &work) {
        if IN_POOL_WORKER.with(Cell::get) {
            work();
        } else {
            std::thread::scope(|sc| fan_out(sc, 0, threads, &work));
        }
    }
}

/// 公开的轻量并行循环（供 `yolowpdf-ocr` 共用同一持久化线程池）。
pub fn parallel_for(items: usize, f: impl Fn(usize) + Sync) {
    let threads = max_threads().min(items);
    for_each(items, threads, || (), |_, i| f(i));
}

/// 一段：(段号, 段)。
type Part<'a> = (usize, &'a mut [f32]);

/// 把 `data` 按 `chunk` 个元素一段切开，连续的若干段归一组，每组交给一个线程；`f(段号, 段)`。
pub(crate) fn for_chunks_mut(
    data: &mut [f32],
    chunk: usize,
    threads: usize,
    f: impl Fn(usize, &mut [f32]) + Sync,
) {
    let mut parts: Vec<Part> = data.chunks_mut(chunk.max(1)).enumerate().collect();
    let threads = threads.min(parts.len());
    if threads <= 1 {
        for (i, s) in parts {
            f(i, s);
        }
        return;
    }
    let per = parts.len().div_ceil(threads);
    let groups: Vec<Mutex<&mut [Part]>> = parts.chunks_mut(per).map(Mutex::new).collect();
    for_each(
        groups.len(),
        threads,
        || (),
        |_, gi| {
            let mut g = groups[gi].lock().unwrap_or_else(|e| e.into_inner());
            for (i, s) in g.iter_mut() {
                f(*i, s);
            }
        },
    );
}

/// 公开的分段并行可变遍历（供 `yolowpdf-ocr` 复用持久化线程池）。
pub fn parallel_chunks_mut(data: &mut [f32], chunk: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = data.len().div_ceil(chunk.max(1));
    let threads = max_threads().min(n);
    for_chunks_mut(data, chunk, threads, f);
}
