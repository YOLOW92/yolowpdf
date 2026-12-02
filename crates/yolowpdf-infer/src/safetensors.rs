//! safetensors 权重读取：支持原生 BF16（`Vec<u16>`，半内存、零精度损失）与按需流式读盘
//! （[`Weights::from_file`] 仅常驻 JSON 头，按张量偏移直接 `pread` 读入最终层结构，避免将
//! 863 MB 大权重文件连同解压副本同时驻留内存导致 3–4× 峰值内存飙升）。

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use crate::{Tensor, hw};

/// 张量原始存储精度。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
}

impl DType {
    pub const fn elem_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::Bf16 => 2,
        }
    }
}

/// 原生权重存储：BF16 权重直接以 `Vec<u16>` 驻留（CPU 内存、GPU 显存与带宽减半），
/// F32 权重以 `Vec<f32>` 驻留（F16 载入时展开为 F32）。
#[derive(Debug, Clone, PartialEq)]
pub enum WeightData {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

impl WeightData {
    pub fn len(&self) -> usize {
        match self {
            WeightData::F32(v) => v.len(),
            WeightData::Bf16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_bf16(&self) -> bool {
        matches!(self, WeightData::Bf16(_))
    }

    pub fn byte_len(&self) -> usize {
        match self {
            WeightData::F32(v) => v.len() * 4,
            WeightData::Bf16(v) => v.len() * 2,
        }
    }

    /// 底层数据起始地址（供 GPU 权重缓存作键；由 `Owner` 保活）。
    pub fn addr(&self) -> usize {
        match self {
            WeightData::F32(v) => v.as_ptr() as usize,
            WeightData::Bf16(v) => v.as_ptr() as usize,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            WeightData::F32(v) => Some(v),
            WeightData::Bf16(_) => None,
        }
    }

    pub fn as_bf16(&self) -> Option<&[u16]> {
        match self {
            WeightData::Bf16(v) => Some(v),
            WeightData::F32(_) => None,
        }
    }

    /// 转为 `Vec<f32>`（BF16 走 AVX2 SIMD 批量解包）。
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            WeightData::F32(v) => v.clone(),
            WeightData::Bf16(v) => {
                let mut out = vec![0f32; v.len()];
                hw::bf16_to_f32_slice(v, &mut out);
                out
            }
        }
    }

    /// 把第 `row` 行（行宽 `cols`）解包写入 `dst`。
    #[inline]
    pub fn copy_row_f32(&self, row: usize, cols: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), cols);
        let at = row * cols;
        match self {
            WeightData::F32(v) => dst.copy_from_slice(&v[at..at + cols]),
            WeightData::Bf16(v) => hw::bf16_to_f32_slice(&v[at..at + cols], dst),
        }
    }
}

/// 带形状的原生权重张量（F32 或 BF16）。
#[derive(Debug, Clone, PartialEq)]
pub struct RawTensor {
    pub shape: Vec<usize>,
    pub data: WeightData,
}

impl RawTensor {
    pub fn new(shape: Vec<usize>, data: WeightData) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "原生权重形状与元素数不符"
        );
        Self { shape, data }
    }

    pub fn from_f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self::new(shape, WeightData::F32(data))
    }

    pub fn from_bf16(shape: Vec<usize>, data: Vec<u16>) -> Self {
        Self::new(shape, WeightData::Bf16(data))
    }

    pub fn tc(&self) -> (usize, usize) {
        assert_eq!(self.shape.len(), 2, "需要 [M, N]，实际 {:?}", self.shape);
        (self.shape[0], self.shape[1])
    }

    pub fn to_f32_tensor(&self) -> Tensor {
        Tensor::new(self.shape.clone(), self.data.to_f32_vec())
    }
}

/// 单个张量的头元信息（不占数据内存）。
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// 相对数据区起点的字节区间 `[start, end)`。
    pub start: usize,
    pub end: usize,
}

enum Backing {
    File { file: Mutex<File>, data_offset: u64 },
    Bytes { buf: Vec<u8>, data_offset: usize },
}

/// safetensors 权重读取器：支持从文件按需读取或从内存切片读取。
pub struct Weights {
    meta: HashMap<String, TensorMeta>,
    backing: Backing,
}

impl std::fmt::Debug for Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Weights")
            .field("tensors", &self.meta.len())
            .finish_non_exhaustive()
    }
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            meta: HashMap::new(),
            backing: Backing::Bytes {
                buf: Vec::new(),
                data_offset: 0,
            },
        }
    }
}

fn parse_header(head: &[u8], data_len: usize) -> Result<HashMap<String, TensorMeta>, String> {
    let json: serde_json::Value =
        serde_json::from_slice(head).map_err(|e| format!("header is not valid JSON: {e}"))?;
    let obj = json.as_object().ok_or("header is not a JSON object")?;
    let mut map = HashMap::with_capacity(obj.len());
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match v["dtype"]
            .as_str()
            .ok_or_else(|| format!("{name} has no dtype"))?
        {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .ok_or_else(|| format!("{name} has no shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or("shape is not an integer")
            })
            .collect::<Result<_, _>>()?;
        let off = v["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("{name} has no data_offsets"))?;
        let offset = |i: usize| {
            off.get(i)
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| format!("{name}: data_offsets needs two integers"))
        };
        let (s, e) = (offset(0)?, offset(1)?);
        if s > e || e > data_len {
            return Err(format!("{name} data out of bounds"));
        }
        let elems = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| format!("{name}: data length does not match the shape"))?;
        let expect_bytes = elems
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| format!("{name}: data length does not match the shape"))?;
        if e - s != expect_bytes {
            return Err(format!("{name}: data length does not match the shape"));
        }
        map.insert(
            name.clone(),
            TensorMeta {
                dtype,
                shape,
                start: s,
                end: e,
            },
        );
    }
    Ok(map)
}

fn decode_raw(dtype: DType, raw: &[u8]) -> WeightData {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &c in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
            WeightData::F32(out)
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(c));
            }
            WeightData::Bf16(out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(c)));
            }
            WeightData::F32(out)
        }
    }
}

fn decode_f32(dtype: DType, raw: &[u8]) -> Vec<f32> {
    match dtype {
        DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        DType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect(),
        DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect(),
    }
}

impl Weights {
    /// 从文件打开 safetensors：仅把 JSON 头读入内存，张量按需读取，峰值内存极低。
    pub fn from_file(path: &Path) -> Result<Weights, String> {
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if file_len < 8 {
            return Err("file too short".into());
        }
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let n = u64::from_le_bytes(len_buf);
        let start = n.checked_add(8).ok_or("header length out of bounds")?;
        if start > file_len {
            return Err("header length out of bounds".into());
        }
        let head_len = usize::try_from(n).map_err(|_| "header length out of bounds")?;
        let mut head = vec![0u8; head_len];
        f.read_exact(&mut head)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let data_len =
            usize::try_from(file_len - start).map_err(|_| "file too large for address space")?;
        let meta = parse_header(&head, data_len)?;
        Ok(Weights {
            meta,
            backing: Backing::File {
                file: Mutex::new(f),
                data_offset: start,
            },
        })
    }

    /// 从内存字节切片读取 safetensors（测试及内存载荷用）。
    pub fn from_bytes(b: &[u8]) -> Result<Weights, String> {
        let n =
            u64::from_le_bytes(b.get(..8).ok_or("file too short")?.try_into().unwrap()) as usize;
        let start = n.checked_add(8).ok_or("header length out of bounds")?;
        let head = b.get(8..start).ok_or("header length out of bounds")?;
        let data_len = b.len() - start;
        let meta = parse_header(head, data_len)?;
        Ok(Weights {
            meta,
            backing: Backing::Bytes {
                buf: b.to_vec(),
                data_offset: start,
            },
        })
    }

    /// 查询张量元信息（零 I/O）。
    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.meta.get(name)
    }

    /// 检查是否包含该张量（零 I/O）。
    pub fn contains(&self, name: &str) -> bool {
        self.meta.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.meta.keys().map(String::as_str)
    }

    fn read_slice<R>(&self, m: &TensorMeta, f: impl FnOnce(&[u8]) -> R) -> Result<R, String> {
        let len = m.end - m.start;
        match &self.backing {
            Backing::Bytes { buf, data_offset } => {
                let s = data_offset + m.start;
                Ok(f(&buf[s..s + len]))
            }
            Backing::File { file, data_offset } => {
                let mut tmp = vec![0u8; len];
                let off = data_offset + m.start as u64;
                let mut guard = file.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .seek(SeekFrom::Start(off))
                    .and_then(|_| guard.read_exact(&mut tmp))
                    .map_err(|e| format!("reading tensor bytes failed: {e}"))?;
                drop(guard);
                Ok(f(&tmp))
            }
        }
    }

    /// 按原生精度读取张量（BF16 保持 `Vec<u16>`，F32 为 `Vec<f32>`）。
    pub fn load_raw(&self, name: &str) -> Result<RawTensor, String> {
        let m = self
            .meta
            .get(name)
            .ok_or_else(|| format!("no {name} in the weights"))?;
        let data = self.read_slice(m, |raw| decode_raw(m.dtype, raw))?;
        Ok(RawTensor::new(m.shape.clone(), data))
    }

    /// 读取并解码为 `f32` [`Tensor`]。
    pub fn get(&self, name: &str) -> Result<Tensor, String> {
        let m = self
            .meta
            .get(name)
            .ok_or_else(|| format!("no {name} in the weights"))?;
        let vals = self.read_slice(m, |raw| decode_f32(m.dtype, raw))?;
        Ok(Tensor::new(m.shape.clone(), vals))
    }

    /// 若存在则读取为 `f32` [`Tensor`]。
    pub fn opt(&self, name: &str) -> Option<Tensor> {
        self.meta.contains_key(name).then(|| self.get(name).ok())?
    }
}

/// IEEE 754 半精度转单精度。
fn f16_to_f32(h: u16) -> f32 {
    let s = u32::from(h >> 15) << 31;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x3FF);
    let bits = match e {
        0 if m == 0 => s,
        0 => {
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3FF) << 13)
        }
        0x1F => s | 0x7F80_0000 | (m << 13),
        _ => s | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(head: &str, data: &[u8]) -> Vec<u8> {
        let mut b = (head.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(head.as_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn reads_a_good_file_and_bf16_raw() {
        let b = file(
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}}"#,
            &[
                1f32.to_le_bytes().as_slice(),
                &((1.5f32.to_bits() >> 16) as u16).to_le_bytes(),
                &(((-2.0f32).to_bits() >> 16) as u16).to_le_bytes(),
            ]
            .concat(),
        );
        let w = Weights::from_bytes(&b).unwrap();
        assert_eq!(w.get("a").unwrap().data, [1.0]);
        let raw = w.load_raw("b").unwrap();
        assert!(raw.data.is_bf16());
        assert_eq!(raw.to_f32_tensor().data, [1.5, -2.0]);
    }

    #[test]
    fn bad_headers_are_errors() {
        for head in [
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,"4"]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]}}"#,
            r#"{"a":[]}"#,
            "[]",
        ] {
            let e = Weights::from_bytes(&file(head, &[0; 4])).unwrap_err();
            assert!(!e.is_empty(), "{head}");
        }
        assert!(Weights::from_bytes(&u64::MAX.to_le_bytes()).is_err());
    }
}
