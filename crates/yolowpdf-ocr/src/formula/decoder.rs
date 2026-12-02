//! mBART 式文本解码器与贪心生成，对应参考实现的 `PPFormulaNetTextModel`、
//! `PPFormulaNetDecoderLayer` 和 `PPFormulaNetForConditionalGeneration`：
//!
//! 词向量 × √d_model + 位置向量（下标偏移 2）→ layernorm_embedding →
//! 每层（前置 LayerNorm）：因果自注意力、对 memory 的交叉注意力、前馈，都带残差 →
//! 末尾 layer_norm → lm_head（无偏置）。
//!
//! 自注意力的 K、V 逐步追加，交叉注意力的 K、V 每层只算一次（见 [`Cache`]）。

use std::path::Path;

use serde_json::Value;
use yolowpdf_gpu::{BatchExec, DevTensor};
use yolowpdf_infer::exec::Exec;
use yolowpdf_infer::{Activation, LayerNorm, Linear, RawTensor, Tensor, WeightData, Weights, ops};

use super::attention::Attention;

/// [协议] `nn.LayerNorm` 的缺省 eps（参考实现没有改它）
const LN_EPS: f32 = 1e-5;
/// [协议] `PPFormulaNetLearnedPositionalEmbedding.offset`：位置下标统一加 2
const POSITION_OFFSET: usize = 2;
/// [协议] 权重名前缀：`PPFormulaNetForConditionalGeneration.model.decoder`
const PREFIX: &str = "model.decoder";

struct Layer {
    self_ln: LayerNorm,
    self_attn: Attention,
    cross_ln: LayerNorm,
    cross_attn: Attention,
    final_ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    act: Activation,
}

/// 一层的缓存：自注意力的 K、V（`[已生成, D]`，逐步追加），交叉注意力的 K、V（`[L, D]`，只算一次）。
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    cross_k: Vec<f32>,
    cross_v: Vec<f32>,
}

/// 一次生成的缓存。
pub(super) struct Cache {
    layers: Vec<LayerCache>,
    /// 已经喂进去的 token 数，也是下一个 token 的位置。
    len: usize,
    /// memory 的长度 L。
    memory_len: usize,
}

impl Cache {
    /// 投机验证失配时把自注意力 KV 缓存截回 `keep_len` 个位置（交叉注意力 KV 不变）。
    fn truncate(&mut self, keep_len: usize, d_model: usize) {
        let keep = keep_len * d_model;
        for l in &mut self.layers {
            l.k.truncate(keep);
            l.v.truncate(keep);
        }
        self.len = keep_len;
    }
}

/// 轻量 MTP 投机预测头（`mtp_heads.{k}`）：`norm(h + gelu(proj(h)))`，共享 `lm_head`。
struct MtpHead {
    proj: Linear,
    norm: LayerNorm,
}

impl MtpHead {
    fn load(w: &Weights, p: &str) -> Result<MtpHead, String> {
        Ok(MtpHead {
            proj: Linear::load(w, &format!("{p}.proj"))?,
            norm: LayerNorm::load(w, &format!("{p}.norm"), LN_EPS)?,
        })
    }

    fn forward(&self, hidden: &Tensor) -> Tensor {
        let mut h = self.proj.forward(hidden);
        Activation::Gelu.apply_all(&mut h);
        self.norm.forward(&ops::add(hidden, &h))
    }

    fn forward_gpu<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        hidden: &DevTensor<'c, 'g>,
    ) -> DevTensor<'c, 'g> {
        let mut h = e.linear(&self.proj, hidden);
        e.act(Activation::Gelu, &mut h);
        e.layer_norm(&self.norm, &e.add(hidden, &h))
    }
}

/// GPU 显存驻留的一层缓存（预分配 `[max_len, D]` 自注意力 KV + 一次算好的交叉 KV）。
struct GpuLayerCache<'c, 'g> {
    k: DevTensor<'c, 'g>,
    v: DevTensor<'c, 'g>,
    cross_k: DevTensor<'c, 'g>,
    cross_v: DevTensor<'c, 'g>,
}

struct GpuCache<'c, 'g> {
    layers: Vec<GpuLayerCache<'c, 'g>>,
    len: usize,
    memory_len: usize,
}

impl Layer {
    fn load(w: &Weights, p: &str, heads: usize, act: Activation) -> Result<Layer, String> {
        Ok(Layer {
            self_ln: LayerNorm::load(w, &format!("{p}.self_attn_layer_norm"), LN_EPS)?,
            self_attn: Attention::load(w, &format!("{p}.self_attn"), heads)?,
            cross_ln: LayerNorm::load(w, &format!("{p}.encoder_attn_layer_norm"), LN_EPS)?,
            cross_attn: Attention::load(w, &format!("{p}.encoder_attn"), heads)?,
            final_ln: LayerNorm::load(w, &format!("{p}.final_layer_norm"), LN_EPS)?,
            fc1: Linear::load(w, &format!("{p}.fc1"))?,
            fc2: Linear::load(w, &format!("{p}.fc2"))?,
            act,
        })
    }

    /// `x` 是新喂入的 `[T, D]`，`past` 是这之前已缓存的长度。
    fn forward(&self, x: Tensor, c: &mut LayerCache, past: usize, memory_len: usize) -> Tensor {
        let n = self.self_ln.forward(&x);
        c.k.extend_from_slice(&self.self_attn.k.forward(&n).data);
        c.v.extend_from_slice(&self.self_attn.v.forward(&n).data);
        let a = self.self_attn.attend(&n, &c.k, &c.v, |i| past + i + 1);
        let x = ops::add(&x, &a);

        let n = self.cross_ln.forward(&x);
        let a = self
            .cross_attn
            .attend(&n, &c.cross_k, &c.cross_v, |_| memory_len);
        let x = ops::add(&x, &a);

        let mut h = self.fc1.forward(&self.final_ln.forward(&x));
        self.act.apply_all(&mut h);
        ops::add(&x, &self.fc2.forward(&h))
    }

    fn forward_gpu<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        x: DevTensor<'c, 'g>,
        c: &mut GpuLayerCache<'c, 'g>,
        past: usize,
        memory_len: usize,
    ) -> DevTensor<'c, 'g> {
        let n = e.layer_norm(&self.self_ln, &x);
        let kn = e.linear(&self.self_attn.k, &n);
        let vn = e.linear(&self.self_attn.v, &n);
        let t = e.shape(&kn)[0];
        e.kv_append_dev(&kn, &vn, &mut c.k, &mut c.v, past);
        drop((kn, vn));
        let a = self
            .self_attn
            .attend_gpu(e, &n, &c.k, &c.v, past + t, past, true);
        let x = e.add(&x, &a);

        let n = e.layer_norm(&self.cross_ln, &x);
        let a = self
            .cross_attn
            .attend_gpu(e, &n, &c.cross_k, &c.cross_v, memory_len, 0, false);
        let x = e.add(&x, &a);

        let mut h = e.linear(&self.fc1, &e.layer_norm(&self.final_ln, &x));
        e.act(self.act, &mut h);
        e.add(&x, &e.linear(&self.fc2, &h))
    }
}

/// 载入好的解码器。
pub struct Decoder {
    /// `[词表, D]`（原生 BF16 / F32，避免加载期展开）
    embed_tokens: RawTensor,
    /// `[最大位置 + 2, D]`（原生 BF16 / F32）
    embed_positions: RawTensor,
    embed_scale: f32,
    layernorm_embedding: LayerNorm,
    layers: Vec<Layer>,
    layer_norm: LayerNorm,
    lm_head: Linear,
    /// 可选的多 token 投机头（无损加速，输出与贪心逐 token 完全一致）。
    mtp_heads: Vec<MtpHead>,
    d_model: usize,
    start: u32,
    eos: u32,
    forced_eos: Option<u32>,
    max_length: usize,
}

fn cfg_usize(c: &Value, key: &str) -> Result<usize, String> {
    c[key]
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| format!("the config has no {key}"))
}

/// 在线后缀周期检测（抗自回归退化重复循环）：返回 `Some((period, repeats))` 时可安全截断
/// `(repeats - 1) * period` 个重复 token，保留 1 份完整片段。
pub(crate) fn detect_repeat_loop(tokens: &[u32]) -> Option<(usize, usize)> {
    let n = tokens.len();
    if n < 12 {
        return None;
    }
    let max_p = 48.min(n / 3);
    for p in 1..=max_p {
        let min_rep = match p {
            1 => 12,
            2..=6 => 6,
            _ => 3,
        };
        if n < p * min_rep {
            continue;
        }
        let pat = &tokens[n - p..n];
        let mut reps = 1usize;
        while n >= (reps + 1) * p && &tokens[n - (reps + 1) * p..n - reps * p] == pat {
            reps += 1;
        }
        if reps >= min_rep {
            return Some((p, reps));
        }
    }
    None
}

impl Decoder {
    /// `dir` 是模型目录：model.safetensors、config.json、generation_config.json。
    pub fn load(dir: &Path) -> Result<Decoder, String> {
        let cfg = crate::read_json(dir, "config.json")?;
        let generation = crate::read_json(dir, "generation_config.json")?;
        let w = crate::read_weights(dir)?;
        Decoder::from_weights(&w, &cfg["text_config"], &generation)
    }

    /// 从已读入的权重构造（和图像编码器共用一次读文件时用）。
    /// `text` 是 config.json 的 `text_config`，`generation` 是 generation_config.json。
    pub fn from_weights(w: &Weights, text: &Value, generation: &Value) -> Result<Decoder, String> {
        let d_model = cfg_usize(text, "d_model")?;
        let heads = cfg_usize(text, "decoder_attention_heads")?;
        if heads == 0 || !d_model.is_multiple_of(heads) {
            return Err(format!(
                "d_model {d_model} is not divisible by {heads} heads"
            ));
        }
        let act = match text["activation_function"].as_str().unwrap_or("") {
            "gelu" => Activation::Gelu,
            "relu" => Activation::Relu,
            "silu" | "swish" => Activation::Silu,
            a => return Err(format!("unsupported activation {a:?}")),
        };
        let layers = (0..cfg_usize(text, "decoder_layers")?)
            .map(|i| Layer::load(w, &format!("{PREFIX}.layers.{i}"), heads, act))
            .collect::<Result<Vec<_>, _>>()?;
        let embed_tokens = w.load_raw(&format!("{PREFIX}.embed_tokens.weight"))?;
        let embed_positions = w.load_raw(&format!("{PREFIX}.embed_positions.weight"))?;
        if embed_tokens.tc().1 != d_model || embed_positions.tc().1 != d_model {
            return Err(format!(
                "token or position embedding size does not match d_model {d_model}"
            ));
        }
        let embed_scale = if text["scale_embedding"].as_bool().unwrap_or(false) {
            (d_model as f32).sqrt()
        } else {
            1.0
        };
        let num_mtp = text["num_mtp_heads"].as_u64().unwrap_or(0) as usize;
        let mtp_heads = (0..num_mtp)
            .map(|k| MtpHead::load(w, &format!("mtp_heads.{k}")))
            .collect::<Result<Vec<_>, _>>()?;
        let token = |key: &str| cfg_usize(generation, key).map(|v| v as u32);
        Ok(Decoder {
            embed_tokens,
            embed_positions,
            embed_scale,
            layernorm_embedding: LayerNorm::load(
                w,
                &format!("{PREFIX}.layernorm_embedding"),
                LN_EPS,
            )?,
            layers,
            layer_norm: LayerNorm::load(w, &format!("{PREFIX}.layer_norm"), LN_EPS)?,
            lm_head: Linear::load(w, "lm_head")?,
            mtp_heads,
            d_model,
            start: token("decoder_start_token_id")?,
            eos: token("eos_token_id")?,
            forced_eos: token("forced_eos_token_id").ok(),
            max_length: cfg_usize(generation, "max_length")?,
        })
    }

    /// generation_config.json 的 `max_length`（含起始 token 的序列总长），传给 [`generate`](Self::generate)。
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// 解码器隐维 `d_model`。
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// 载入的 MTP 投机头数量（0 表示标准逐 token 贪心解码）。
    pub fn num_mtp_heads(&self) -> usize {
        self.mtp_heads.len()
    }

    /// 贪心生成（严格无截断，用于精确数学对照与单元测试）。
    pub fn generate(&self, memory: &Tensor, max_len: usize) -> Result<Vec<u32>, String> {
        self.generate_inner(memory, max_len, false)
    }

    /// 带在线后缀周期防退化循环保护的贪心生成（生产公式识别使用，防止复杂公式陷入 1024-token 死循环）。
    pub fn generate_guarded(&self, memory: &Tensor, max_len: usize) -> Result<Vec<u32>, String> {
        self.generate_inner(memory, max_len, true)
    }

    fn generate_inner(
        &self,
        memory: &Tensor,
        max_len: usize,
        guard_loop: bool,
    ) -> Result<Vec<u32>, String> {
        if self.mtp_heads.is_empty() {
            self.generate_greedy_inner(memory, max_len, guard_loop)
        } else {
            self.generate_speculative_inner(memory, max_len, guard_loop)
        }
    }

    /// 标准逐 token 贪心生成。
    pub fn generate_greedy(&self, memory: &Tensor, max_len: usize) -> Result<Vec<u32>, String> {
        self.generate_greedy_inner(memory, max_len, false)
    }

    fn generate_greedy_inner(
        &self,
        memory: &Tensor,
        max_len: usize,
        guard_loop: bool,
    ) -> Result<Vec<u32>, String> {
        let max_len = max_len.min(self.max_positions());
        let mut cache = self.new_cache(memory)?;
        let mut last = self.start;
        let mut out = Vec::new();
        for len in 1..max_len {
            let hidden = self.forward(&[last], &mut cache)?;
            let next = match self.forced_eos {
                Some(f) if len + 1 == max_len => f,
                _ => argmax(&self.logits(&hidden)?),
            };
            if next == self.eos {
                break;
            }
            out.push(next);
            if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                out.truncate(out.len() - (r - 1) * p);
                break;
            }
            last = next;
        }
        Ok(out)
    }

    /// 无损 MTP 自投机贪心生成：一次前向批量验证 `1 + K` 个候选 token，结果与 [`Self::generate_greedy`]
    /// 严格逐 token 一致。
    pub fn generate_speculative(
        &self,
        memory: &Tensor,
        max_len: usize,
    ) -> Result<Vec<u32>, String> {
        self.generate_speculative_inner(memory, max_len, false)
    }

    fn generate_speculative_inner(
        &self,
        memory: &Tensor,
        max_len: usize,
        guard_loop: bool,
    ) -> Result<Vec<u32>, String> {
        let max_len = max_len.min(self.max_positions());
        let mut cache = self.new_cache(memory)?;
        let mut out = Vec::new();
        if max_len <= 1 {
            return Ok(out);
        }
        let h0 = self.forward(&[self.start], &mut cache)?;
        let mut nxt = match self.forced_eos {
            Some(f) if 2 == max_len => f,
            _ => argmax(&self.logits(&h0)?),
        };
        if nxt == self.eos {
            return Ok(out);
        }
        out.push(nxt);
        let mut last_h = h0;
        let d = self.d_model;

        while 1 + out.len() < max_len {
            let cur_len = 1 + out.len();
            let max_draft = (max_len - cur_len).min(1 + self.mtp_heads.len());
            let mut draft = Vec::with_capacity(max_draft);
            draft.push(nxt);
            for head in self.mtp_heads.iter().take(max_draft - 1) {
                let mh = head.forward(&last_h);
                let dtok = argmax(&self.logits(&mh)?);
                draft.push(dtok);
                if dtok == self.eos {
                    break;
                }
            }

            let past_before = cache.len;
            let hidden = self.forward(&draft, &mut cache)?;
            let all_logits = self.lm_head.forward(&hidden);
            if all_logits.data.iter().any(|v| !v.is_finite()) {
                return Err("NaN or infinity in the logits".into());
            }
            let vocab = all_logits.shape[1];

            let mut matched_all = true;
            for (j, &cand) in draft.iter().enumerate().skip(1) {
                let seq_len = 1 + out.len();
                let row = &all_logits.data[(j - 1) * vocab..j * vocab];
                let true_tok = match self.forced_eos {
                    Some(f) if seq_len + 1 == max_len => f,
                    _ => argmax(row),
                };
                if true_tok == cand {
                    if true_tok == self.eos {
                        return Ok(out);
                    }
                    out.push(true_tok);
                    if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                        out.truncate(out.len() - (r - 1) * p);
                        return Ok(out);
                    }
                } else {
                    if true_tok == self.eos {
                        return Ok(out);
                    }
                    out.push(true_tok);
                    if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                        out.truncate(out.len() - (r - 1) * p);
                        return Ok(out);
                    }
                    nxt = true_tok;
                    last_h = Tensor::new(vec![1, d], hidden.data[(j - 1) * d..j * d].to_vec());
                    cache.truncate(past_before + j, d);
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                let seq_len = 1 + out.len();
                let last_idx = draft.len() - 1;
                let row = &all_logits.data[last_idx * vocab..(last_idx + 1) * vocab];
                let bonus = match self.forced_eos {
                    Some(f) if seq_len + 1 == max_len => f,
                    _ => argmax(row),
                };
                if bonus == self.eos {
                    return Ok(out);
                }
                out.push(bonus);
                if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                    out.truncate(out.len() - (r - 1) * p);
                    return Ok(out);
                }
                nxt = bonus;
                last_h = Tensor::new(
                    vec![1, d],
                    hidden.data[last_idx * d..(last_idx + 1) * d].to_vec(),
                );
            }
        }
        Ok(out)
    }

    /// 全程显存驻留解码（无循环截断，用于 GPU vs CPU 精确对照测试）。
    pub fn generate_on_gpu<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        memory: &DevTensor<'c, 'g>,
        max_len: usize,
    ) -> Result<Vec<u32>, String> {
        self.generate_on_gpu_inner(e, memory, max_len, false)
    }

    /// 全程显存驻留解码（带在线后缀周期防退化循环保护）：每步 MTP-4 仅回传 `<= 5` 个 `u32`（`<= 20 B`）。
    pub fn generate_guarded_on_gpu<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        memory: &DevTensor<'c, 'g>,
        max_len: usize,
    ) -> Result<Vec<u32>, String> {
        self.generate_on_gpu_inner(e, memory, max_len, true)
    }

    fn new_gpu_cache<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        memory: &DevTensor<'c, 'g>,
        max_len: usize,
    ) -> Result<GpuCache<'c, 'g>, String> {
        let mshape = e.shape(memory);
        if mshape.len() != 2 || mshape[1] != self.d_model || mshape[0] == 0 {
            return Err(format!(
                "memory must be [L, {}], got {:?}",
                self.d_model, mshape
            ));
        }
        let layers = self
            .layers
            .iter()
            .map(|l| GpuLayerCache {
                k: e.alloc_kv(max_len, self.d_model),
                v: e.alloc_kv(max_len, self.d_model),
                cross_k: e.linear(&l.cross_attn.k, memory),
                cross_v: e.linear(&l.cross_attn.v, memory),
            })
            .collect();
        Ok(GpuCache {
            layers,
            len: 0,
            memory_len: mshape[0],
        })
    }

    fn forward_gpu<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        ids: &[u32],
        cache: &mut GpuCache<'c, 'g>,
    ) -> Result<DevTensor<'c, 'g>, String> {
        let vocab = self.embed_tokens.tc().0;
        let past = cache.len;
        if past + ids.len() > self.max_positions() {
            return Err(format!(
                "sequence length {} exceeds the position table of {}",
                past + ids.len(),
                self.max_positions()
            ));
        }
        for &id in ids {
            if id as usize >= vocab {
                return Err(format!("token {id} is outside the vocabulary of {vocab}"));
            }
        }
        let emb = e.embed_lookup_dev(
            ids,
            &self.embed_tokens,
            &self.embed_positions,
            self.embed_scale,
            past + POSITION_OFFSET,
        );
        let mut x = e.layer_norm(&self.layernorm_embedding, &emb);
        drop(emb);
        for (layer, c) in self.layers.iter().zip(&mut cache.layers) {
            x = layer.forward_gpu(e, x, c, past, cache.memory_len);
        }
        cache.len += ids.len();
        Ok(e.layer_norm(&self.layer_norm, &x))
    }

    fn generate_on_gpu_inner<'c, 'g>(
        &self,
        e: &BatchExec<'c, 'g>,
        memory: &DevTensor<'c, 'g>,
        max_len: usize,
        guard_loop: bool,
    ) -> Result<Vec<u32>, String> {
        let max_len = max_len.min(self.max_positions());
        let mut out = Vec::new();
        if max_len <= 1 {
            return Ok(out);
        }
        let mut cache = self.new_gpu_cache(e, memory, max_len)?;

        if self.mtp_heads.is_empty() {
            let mut last = self.start;
            for len in 1..max_len {
                let hidden = self.forward_gpu(e, &[last], &mut cache)?;
                let next = match self.forced_eos {
                    Some(f) if len + 1 == max_len => f,
                    _ => {
                        let logits = e.linear(&self.lm_head, &hidden);
                        e.argmax_rows_dev(&logits)?[0]
                    }
                };
                if next == self.eos {
                    break;
                }
                out.push(next);
                if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                    out.truncate(out.len() - (r - 1) * p);
                    break;
                }
                last = next;
            }
            return Ok(out);
        }

        // MTP 显存驻留无损自投机解码
        let h0 = self.forward_gpu(e, &[self.start], &mut cache)?;
        let mut nxt = match self.forced_eos {
            Some(f) if 2 == max_len => f,
            _ => {
                let logits = e.linear(&self.lm_head, &h0);
                e.argmax_rows_dev(&logits)?[0]
            }
        };
        if nxt == self.eos {
            return Ok(out);
        }
        out.push(nxt);
        let mut last_h = h0;

        while 1 + out.len() < max_len {
            let cur_len = 1 + out.len();
            let max_draft = (max_len - cur_len).min(1 + self.mtp_heads.len());
            let mut draft = Vec::with_capacity(max_draft);
            draft.push(nxt);
            for head in self.mtp_heads.iter().take(max_draft - 1) {
                let mh = head.forward_gpu(e, &last_h);
                let mlogits = e.linear(&self.lm_head, &mh);
                let dtok = e.argmax_rows_dev(&mlogits)?[0];
                draft.push(dtok);
                if dtok == self.eos {
                    break;
                }
            }

            let past_before = cache.len;
            let hidden = self.forward_gpu(e, &draft, &mut cache)?;
            let all_logits = e.linear(&self.lm_head, &hidden);
            let pred = e.argmax_rows_dev(&all_logits)?;

            let mut matched_all = true;
            for (j, &cand) in draft.iter().enumerate().skip(1) {
                let seq_len = 1 + out.len();
                let true_tok = match self.forced_eos {
                    Some(f) if seq_len + 1 == max_len => f,
                    _ => pred[j - 1],
                };
                if true_tok == cand {
                    if true_tok == self.eos {
                        return Ok(out);
                    }
                    out.push(true_tok);
                    if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                        out.truncate(out.len() - (r - 1) * p);
                        return Ok(out);
                    }
                } else {
                    if true_tok == self.eos {
                        return Ok(out);
                    }
                    out.push(true_tok);
                    if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                        out.truncate(out.len() - (r - 1) * p);
                        return Ok(out);
                    }
                    nxt = true_tok;
                    last_h = e.slice_row(&hidden, j - 1);
                    cache.len = past_before + j;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                let seq_len = 1 + out.len();
                let last_idx = draft.len() - 1;
                let bonus = match self.forced_eos {
                    Some(f) if seq_len + 1 == max_len => f,
                    _ => pred[last_idx],
                };
                if bonus == self.eos {
                    return Ok(out);
                }
                out.push(bonus);
                if guard_loop && let Some((p, r)) = detect_repeat_loop(&out) {
                    out.truncate(out.len() - (r - 1) * p);
                    return Ok(out);
                }
                nxt = bonus;
                last_h = e.slice_row(&hidden, last_idx);
            }
        }
        Ok(out)
    }

    /// 位置向量表能容纳的序列长度。
    fn max_positions(&self) -> usize {
        self.embed_positions.tc().0.saturating_sub(POSITION_OFFSET)
    }

    /// 建一次生成的缓存：交叉注意力的 K、V 每层在这里算一次。
    pub(super) fn new_cache(&self, memory: &Tensor) -> Result<Cache, String> {
        if memory.shape.len() != 2 || memory.shape[1] != self.d_model || memory.shape[0] == 0 {
            return Err(format!(
                "memory must be [L, {}], got {:?}",
                self.d_model, memory.shape
            ));
        }
        let layers = self
            .layers
            .iter()
            .map(|l| LayerCache {
                k: Vec::new(),
                v: Vec::new(),
                cross_k: l.cross_attn.k.forward(memory).data,
                cross_v: l.cross_attn.v.forward(memory).data,
            })
            .collect();
        Ok(Cache {
            layers,
            len: 0,
            memory_len: memory.shape[0],
        })
    }

    /// 喂入新的 token（接在缓存之后），返回这些 token 的隐状态 `[T, D]`。
    pub(super) fn forward(&self, ids: &[u32], cache: &mut Cache) -> Result<Tensor, String> {
        let (vocab, d) = self.embed_tokens.tc();
        let (past, memory_len) = (cache.len, cache.memory_len);
        if past + ids.len() > self.max_positions() {
            return Err(format!(
                "sequence length {} exceeds the position table of {}",
                past + ids.len(),
                self.max_positions()
            ));
        }
        let mut x = vec![0.0f32; ids.len() * d];
        let mut tok_buf = vec![0.0f32; d];
        let mut pos_buf = vec![0.0f32; d];
        for (i, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= vocab {
                return Err(format!("token {id} is outside the vocabulary of {vocab}"));
            }
            let tok_off = id * d;
            let pos_off = (past + i + POSITION_OFFSET) * d;
            read_row(&self.embed_tokens.data, tok_off, &mut tok_buf);
            read_row(&self.embed_positions.data, pos_off, &mut pos_buf);
            let dst = &mut x[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] = tok_buf[j] * self.embed_scale + pos_buf[j];
            }
        }
        let mut x = self
            .layernorm_embedding
            .forward(&Tensor::new(vec![ids.len(), d], x));
        for (layer, c) in self.layers.iter().zip(&mut cache.layers) {
            x = layer.forward(x, c, past, memory_len);
        }
        cache.len += ids.len();
        Ok(self.layer_norm.forward(&x))
    }

    /// 隐状态最后一行的 logits。出现 NaN 或无穷时报错，不让它变成一串看似正常的 token。
    pub(super) fn logits(&self, hidden: &Tensor) -> Result<Vec<f32>, String> {
        let (t, d) = hidden.tc();
        let last = Tensor::new(vec![1, d], hidden.data[(t - 1) * d..].to_vec());
        let y = self.lm_head.forward(&last).data;
        if y.iter().any(|v| !v.is_finite()) {
            return Err("NaN or infinity in the logits".into());
        }
        Ok(y)
    }
}

#[inline]
fn read_row(w: &WeightData, off: usize, dst: &mut [f32]) {
    let n = dst.len();
    match w {
        WeightData::F32(v) => dst.copy_from_slice(&v[off..off + n]),
        WeightData::Bf16(v) => yolowpdf_infer::hw::bf16_to_f32_slice(&v[off..off + n], dst),
    }
}

/// 最大值的下标，相同时取最前面的（`torch.argmax`）。
fn argmax(v: &[f32]) -> u32 {
    let (mut arg, mut m) = (0, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > m {
            (arg, m) = (i, x);
        }
    }
    arg as u32
}

#[cfg(test)]
#[path = "decoder_tests.rs"]
mod tests;
