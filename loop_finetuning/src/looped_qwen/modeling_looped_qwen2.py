"""Inkling-2-Mini-style fixed multi-pass looped retrofit of a pretrained Qwen2 decoder.

    h        = embed(ids)
    h        = layers[0:9](h)                                  # prelude, once
    for pass p = 1..P:                                         # P = loop_num_passes (default 3)
        x = h                                                  # EVERY pass starts from the prelude output
        x = layers[9:18](x)   (block A, shared params)         # block write a_p = sum of attn+MLP updates
        x = layers[18:27](x)  (block B, shared params)         # block write b_p
        (pass p >= 2 reads A_{p-1}=rms(a_{p-1}), B_{p-1}=rms(b_{p-1}) at every middle layer's Q/K/V/MLP input)
    h        = layers[27:36](x_P)                              # final block, once, on the last pass only
    logits   = lm_head(norm(h))                                # tied to embed_tokens

Read site (per middle layer: Q, K, V and MLP; reused on passes 2 and 3):
    w      = softmax([u.A, u.B] / sqrt(H))            (per token, over the TWO blocks)
    m      = w0 * A + w1 * B
    z      = P(concat(rms(x), rms(m)))                (rank 64, no bias)
    x_mix  = (1 - tanh(F z)) * x + tanh(G z) * m      (F, G zero-init -> identity at init)
All of the above is computed in FP32. Q/K/V: input_layernorm(x_mix_{q,k,v}) -> own pretrained projection.
MLP: post_attention_layernorm(x_mix_mlp) -> MLP. Sublayer outputs are added to the ORIGINAL residual.

Attention backends:
  * packed training: ``cu_seqlens``/``max_seqlen`` -> torch varlen flash attention (no padding, no cache)
  * everything else: the HF attention interface (sdpa/eager) with HF masks and a DynamicCache holding one
    KV cache per (layer, pass): 36 + (P-1)*18 = 72 cache layers for the default layout.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from .configuration_looped_qwen2 import LoopedQwen2Config

try:  # torch >= 2.10
    from torch.nn.attention.varlen import varlen_attn
except Exception:  # pragma: no cover
    varlen_attn = None


# ------------------------------------------------------------------------------------------------ helpers
def acc_dtype(t: torch.Tensor) -> torch.dtype:
    """FP32 for bf16/fp16/fp32 tensors; FP64 stays FP64 (exactness tests)."""
    return torch.promote_types(t.dtype, torch.float32)


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS normalisation without a learned scale, computed (and returned) in FP32 (or FP64)."""
    x = x.to(acc_dtype(x))
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def qwen_rms_norm(norm: Qwen2RMSNorm, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Qwen2RMSNorm with an FP32 (or BF16) input; bit-identical to ``norm(x)`` when ``x`` is ``out_dtype``.

    Qwen2RMSNorm: weight * (x.float() * rsqrt(mean(x^2) + eps)).to(input_dtype). Here the cast goes to
    ``out_dtype`` (the dtype of the pretrained matmuls) instead of the input dtype, so FP32 mixed inputs are
    normalised in FP32 and only then rounded.
    """
    h = x.to(acc_dtype(x))
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight * h.to(out_dtype)


# --------------------------------------------------------------------------------------- loop modules
class LoopGateDownProj(nn.Linear):
    """P: (2H -> rank), bias-free, random init."""


class LoopGateUpProj(nn.Linear):
    """F (keep / forget) or G (gain / message): (rank -> H), bias-free, zero init."""


class LoopMessageGate(nn.Module):
    """x_mixed = (1 - tanh(F z)) * x + tanh(G z) * m,   z = P([rms(x), rms(m)])   -- all FP32."""

    def __init__(self, config: LoopedQwen2Config):
        super().__init__()
        h, r = config.hidden_size, config.loop_gate_rank
        self.eps = config.rms_norm_eps
        self.down_proj = LoopGateDownProj(2 * h, r, bias=False, dtype=torch.float32)  # P
        self.keep_proj = LoopGateUpProj(r, h, bias=False, dtype=torch.float32)  # F
        self.gain_proj = LoopGateUpProj(r, h, bias=False, dtype=torch.float32)  # G

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        ct = torch.promote_types(acc_dtype(x), acc_dtype(m))
        x, m = x.to(ct), m.to(ct)
        z = F.linear(torch.cat([unweighted_rms_norm(x, self.eps), unweighted_rms_norm(m, self.eps)], -1),
                     self.down_proj.weight.to(ct))
        keep = 1.0 - torch.tanh(F.linear(z, self.keep_proj.weight.to(ct)))
        gain = torch.tanh(F.linear(z, self.gain_proj.weight.to(ct)))
        if getattr(self, "stats", None) is not None:  # diagnostics only (off by default)
            self.stats["keep"] += keep.mean().item()
            self.stats["gain_abs"] += gain.abs().mean().item()
            self.stats["n"] += 1
        return keep * x + gain * m


class LoopReadSite(nn.Module):
    """Reader u (per site) + keep/gain gate. Softmax over the two block writes, independently per token."""

    def __init__(self, config: LoopedQwen2Config):
        super().__init__()
        self.reader = nn.Parameter(torch.zeros(config.hidden_size, dtype=torch.float32))  # u
        self.gate = LoopMessageGate(config)
        self.inv_sqrt_h = 1.0 / math.sqrt(config.hidden_size)

    def read(self, writes: torch.Tensor) -> torch.Tensor:
        """writes: [..., n_blocks, H] (already unweighted-RMS-normalised, FP32) -> message [..., H] FP32."""
        u = self.reader.to(writes.dtype)
        scores = torch.matmul(writes, u) * self.inv_sqrt_h  # [..., n_blocks]
        weights = torch.softmax(scores, dim=-1)
        if getattr(self, "stats", None) is not None:
            self.stats["w_blockA"] += weights[..., 0].mean().item()
            self.stats["n"] += 1
        return torch.matmul(weights.unsqueeze(-2), writes).squeeze(-2)

    def forward(self, x: torch.Tensor, writes: torch.Tensor) -> torch.Tensor:
        return self.gate(x, self.read(writes))


class LoopAttnSites(nn.Module):
    """The Q, K and V read sites of one middle layer (one FSDP-free unit, called once per layer call)."""

    def __init__(self, config: LoopedQwen2Config):
        super().__init__()
        self.q = LoopReadSite(config)
        self.k = LoopReadSite(config)
        self.v = LoopReadSite(config)

    def forward(self, x, writes):
        return self.q(x, writes), self.k(x, writes), self.v(x, writes)


class LoopMlpSite(nn.Module):
    def __init__(self, config: LoopedQwen2Config):
        super().__init__()
        self.mlp = LoopReadSite(config)

    def forward(self, x, writes):
        return self.mlp(x, writes)


# ------------------------------------------------------------------------------------- decoder layer
class LoopedQwen2DecoderLayer(Qwen2DecoderLayer):
    """Qwen2 decoder layer (same parameter names) with optional cross-pass read sites.

    Returns ``(hidden_states, write)`` where ``write = attn_update + mlp_update`` in FP32 (or None).
    """

    def __init__(self, config: LoopedQwen2Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.config = config
        self.layer_idx = layer_idx
        self.is_loop_layer = config.loop_middle_start <= layer_idx < config.loop_middle_end
        if self.is_loop_layer:
            self.loop_attn = LoopAttnSites(config)
            self.loop_mlp = LoopMlpSite(config)

    def _attention(self, q_in, k_in, v_in, position_embeddings, attention_mask, cache, cache_idx, varlen):
        attn = self.self_attn
        bsz, q_len = q_in.shape[:2]
        cos, sin = position_embeddings
        if varlen is not None:
            # packed sequences, batch dim 1: layout (T, heads, head_dim), RoPE with per-document positions
            cu_seqlens, max_seqlen = varlen
            shape = (bsz, q_len, -1, attn.head_dim)
            q = attn.q_proj(q_in).view(shape)
            k = attn.k_proj(k_in).view(shape)
            v = attn.v_proj(v_in).view(shape)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            if q.is_cuda and varlen_attn is not None and q.dtype in (torch.bfloat16, torch.float16):
                out = varlen_attn(q[0], k[0], v[0], cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                                  scale=attn.scaling, window_size=(-1, 0), enable_gqa=True)
            else:  # exact fallback (CPU / FP32 tests): causal SDPA per packed segment
                cu = cu_seqlens.tolist()
                segs = []
                for a, b in zip(cu[:-1], cu[1:]):
                    qs, ks, vs = (t[0, a:b].transpose(0, 1) for t in (q, k, v))
                    segs.append(F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=attn.scaling,
                                                                enable_gqa=True).transpose(0, 1))
                out = torch.cat(segs, 0)
            out = out.reshape(bsz, q_len, -1)
        else:
            shape = (bsz, q_len, -1, attn.head_dim)
            q = attn.q_proj(q_in).view(shape).transpose(1, 2)
            k = attn.k_proj(k_in).view(shape).transpose(1, 2)
            v = attn.v_proj(v_in).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if cache is not None:
                k, v = cache.update(k, v, cache_idx)
            interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward)
            out, _ = interface(attn, q, k, v, attention_mask,
                               dropout=0.0 if not self.training else attn.attention_dropout,
                               scaling=attn.scaling, sliding_window=attn.sliding_window)
            out = out.reshape(bsz, q_len, -1).contiguous()
        return attn.o_proj(out)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, cache_idx=None,
                writes=None, varlen=None, return_write=False, identity_gates=False, **kwargs):
        dtype = hidden_states.dtype
        residual = hidden_states
        use_msgs = writes is not None and not identity_gates
        if use_msgs:
            xq, xk, xv = self.loop_attn(hidden_states, writes)  # FP32 mixed inputs
            q_in = qwen_rms_norm(self.input_layernorm, xq, dtype)
            k_in = qwen_rms_norm(self.input_layernorm, xk, dtype)
            v_in = qwen_rms_norm(self.input_layernorm, xv, dtype)
        else:  # native Qwen path
            q_in = k_in = v_in = qwen_rms_norm(self.input_layernorm, hidden_states, dtype)
        attn_update = self._attention(q_in, k_in, v_in, position_embeddings, attention_mask, cache,
                                      self.layer_idx if cache_idx is None else cache_idx, varlen)
        hidden_states = residual + attn_update  # ORIGINAL residual

        mlp_in = self.loop_mlp(hidden_states, writes) if use_msgs else hidden_states
        mlp_update = self.mlp(qwen_rms_norm(self.post_attention_layernorm, mlp_in, dtype))
        hidden_states = hidden_states + mlp_update  # ORIGINAL (post-attention) residual
        ct = acc_dtype(attn_update)
        write = attn_update.to(ct) + mlp_update.to(ct) if return_write else None
        return hidden_states, write


# ------------------------------------------------------------------------------------------- models
class LoopedQwen2PreTrainedModel(PreTrainedModel):
    config_class = LoopedQwen2Config
    config: LoopedQwen2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LoopedQwen2DecoderLayer"]
    _supports_flash_attn = False  # packed training uses torch varlen attention directly
    _supports_sdpa = True
    _supports_flex_attn = False
    _supports_attention_backend = True
    _can_compile_fullgraph = False
    _keep_in_fp32_modules_strict = ["loop_attn", "loop_mlp"]

    def _init_weights(self, module):
        if isinstance(module, LoopGateDownProj):
            init.normal_(module.weight, mean=0.0, std=self.config.loop_gate_init_std)
        elif isinstance(module, LoopGateUpProj):
            init.zeros_(module.weight)
        elif isinstance(module, LoopReadSite):
            init.zeros_(module.reader)
        else:
            super()._init_weights(module)


class LoopedQwen2Model(LoopedQwen2PreTrainedModel):
    def __init__(self, config: LoopedQwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LoopedQwen2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        if "sliding_attention" in config.layer_types:
            raise NotImplementedError("sliding-window Qwen2 layers are not supported by the looped retrofit")
        self.post_init()

    # ---- cache: one KV cache per (layer, pass) -------------------------------------------------------
    def cache_index(self, layer_idx: int, pass_idx: int) -> int:
        cfg = self.config
        if pass_idx == 0 or not (cfg.loop_middle_start <= layer_idx < cfg.loop_middle_end):
            return layer_idx
        return cfg.num_hidden_layers + (pass_idx - 1) * cfg.num_loop_layers + (layer_idx - cfg.loop_middle_start)

    def _prepare_cache(self, cache: Cache, num_passes: int):
        need = self.config.num_cache_layers(num_passes)
        have = len(cache.layers)
        if have == need:
            return
        if have > need or cache.get_seq_length() > 0:
            raise ValueError(f"cache has {have} layers but this forward needs {need} (one per layer and pass); "
                             "do not change loop_num_passes in the middle of a cached generation")
        if getattr(cache, "layer_class_to_replicate", None) is not None:
            return  # lazily-growing cache
        for _ in range(need - have):
            cache.layers.append(DynamicLayer())

    def _run(self, layer, hidden, kw):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            writes = kw.get("writes")
            rest = {k: v for k, v in kw.items() if k != "writes"}

            def fn(h, w):
                return layer(h, writes=w, **rest)

            return checkpoint(fn, hidden, writes, use_reentrant=False)
        return layer(hidden, **kw)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, cu_seqlens=None, max_seqlen=None, loop_num_passes=None,
                loop_force_identity_gates=None, **kwargs) -> BaseModelOutputWithPast:
        cfg = self.config
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        n_pass = cfg.loop_num_passes if loop_num_passes is None else int(loop_num_passes)
        identity = cfg.loop_force_identity_gates if loop_force_identity_gates is None else bool(loop_force_identity_gates)
        if n_pass < 1:
            raise ValueError("loop_num_passes must be >= 1")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        use_cache = cfg.use_cache if use_cache is None else use_cache
        if self.training and cache is not None:
            raise ValueError("KV caching is disabled during training")

        varlen = None
        if cu_seqlens is not None:
            if inputs_embeds.shape[0] != 1 or position_ids is None or cache is not None or use_cache:
                raise ValueError("packed (cu_seqlens) forward needs batch size 1, explicit position_ids, no cache")
            varlen = (cu_seqlens, int(max_seqlen))
            use_cache = False

        if use_cache and cache is None:
            cache = DynamicCache(config=cfg)
        if cache is not None:
            self._prepare_cache(cache, n_pass)

        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past).unsqueeze(0)

        mask = None
        if varlen is None:
            mask = attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            if not isinstance(attention_mask, dict):
                mask = create_causal_mask(config=cfg, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                          cache=cache, position_ids=position_ids)

        hidden = inputs_embeds
        pos_emb = self.rotary_emb(hidden, position_ids)
        base = dict(position_embeddings=pos_emb, attention_mask=mask, cache=cache, varlen=varlen)

        start, end = cfg.loop_middle_start, cfg.loop_middle_end
        for i in range(0, start):  # prelude
            hidden, _ = self._run(self.layers[i], hidden, dict(base, cache_idx=i))

        prelude_out = hidden
        writes = None  # normalised block writes of the previous pass: [B, T, n_blocks, H] FP32
        for p in range(n_pass):
            x = prelude_out  # every pass starts from the same prelude output
            need_writes = (p < n_pass - 1) and not identity
            block_writes = []
            for (b0, b1) in cfg.loop_blocks:
                acc = None
                for i in range(b0, b1):
                    x, w = self._run(self.layers[i], x, dict(base, cache_idx=self.cache_index(i, p), writes=writes,
                                                              return_write=need_writes, identity_gates=identity))
                    if need_writes:
                        acc = w if acc is None else acc + w  # FP32 accumulation of attn+MLP updates
                block_writes.append(acc)
            if need_writes:  # only completed writes of the preceding pass are visible to the next one
                writes = torch.stack([unweighted_rms_norm(a, cfg.rms_norm_eps) for a in block_writes], dim=-2)
            hidden = x

        for i in range(end, cfg.num_hidden_layers):  # final block, once, on the last pass output
            hidden, _ = self._run(self.layers[i], hidden, dict(base, cache_idx=i))

        hidden = qwen_rms_norm(self.norm, hidden, hidden.dtype)  # == self.norm(hidden) for bf16/fp32
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache if use_cache else None)


class LoopedQwen2ForCausalLM(LoopedQwen2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: LoopedQwen2Config):
        super().__init__(config)
        self.model = LoopedQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def enable_loop_gradient_checkpointing(self, enable: bool = True):
        self.model.gradient_checkpointing = enable

    def loop_parameters(self):
        return [p for n, p in self.named_parameters() if ".loop_attn." in n or ".loop_mlp." in n]

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, target_ids=None, loss_chunk_size=4096,
                **kwargs) -> CausalLMOutputWithPast:
        """``target_ids`` (training): already-shifted next-token targets aligned with the input positions,
        -100 where unsupervised. Returns ``loss`` = SUM of token cross-entropies (FP32) and skips the full
        logits tensor (chunked + checkpointed CE). ``labels``: standard HF (unshifted) mean loss."""
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        hidden = out.last_hidden_state
        if target_ids is not None:
            loss = chunked_cross_entropy_sum(hidden, self.lm_head.weight, target_ids, loss_chunk_size)
            return CausalLMOutputWithPast(loss=loss, logits=None, cache=out.cache)
        logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=out.cache)


def _ce_chunk(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, ignore_index=-100, reduction="sum")


def chunked_cross_entropy_sum(hidden, weight, targets, chunk_size=4096):
    """Sum of FP32 token CE over supervised positions without materialising [T, vocab] logits."""
    h = hidden.reshape(-1, hidden.shape[-1])
    t = targets.reshape(-1)
    sel = (t != -100).nonzero(as_tuple=True)[0]
    if sel.numel() == 0:  # keep the autograd graph connected (zero gradient) for distributed collectives
        return hidden.float().sum() * 0.0 + weight.float().sum() * 0.0
    h, t = h.index_select(0, sel), t.index_select(0, sel)
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk_size):
        hs, ts = h[s:s + chunk_size], t[s:s + chunk_size]
        if torch.is_grad_enabled():
            total = total + checkpoint(_ce_chunk, hs, weight, ts, use_reentrant=False)
        else:
            total = total + _ce_chunk(hs, weight, ts)
    return total


__all__ = ["LoopedQwen2ForCausalLM", "LoopedQwen2Model", "LoopedQwen2PreTrainedModel", "LoopedQwen2DecoderLayer"]
