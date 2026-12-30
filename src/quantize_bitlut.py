#!/usr/bin/env python3
"""
Phase 2 (v2): BitLUT-PTQ — SOTA Layer-by-Layer Streaming Ultra-Low-Bit Mixed-Precision PTQ
Key innovations:
  1. Asymmetric Gaussian-Optimal 2-bit Lloyd-Max Bit-Plane Codebook:
       w ≈ z_g + s_g * (alpha*(2*b1 - 1) + beta*(2*b0 - 1))
     where alpha=0.9815, beta=0.5285, s_g in FP16, z_g in INT8 (scaled by s_g/32) -> only 3B/group!
     Maps directly to AVX-512 vpshufb T-MAC LUT-GEMV with 1 scalar FMA for z_g * sum(x_g).
  2. Activation-Aware Salient Channel Preservation (0.81% < 1% input channels in INT8 residual).
  3. Dampened Block-wise Streaming Hessian Error Compensation (GPTQ, damp=0.05, clean FP32 calib).
  4. Frequency-Tiered Tied Embeddings: 4-bit (g=128) for core 65,536 vocab + 2-bit (g=128) for tail 86,400 vocab.
     Total .blut size ~151 MiB -> >= 6.2x vs FP16, >= 12.4x vs FP32!
"""
import os
import gc
import time
import json
import math
import struct
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval_baselines import (
    MODEL_DIR, WT_TEST_PATH, ARC_TEST_PATH, SEQ_LEN, WT_MAX_CHUNKS, ARC_NUM_SAMPLES,
    get_rss_mb, load_wikitext2_chunks, eval_wikitext2_ppl, eval_arc_easy
)

WT_TRAIN_PATH = os.path.join(os.environ.get("BITLUT_DATA_DIR", "data"), "wikitext2/wikitext-2-raw-v1/train-00000-of-00001.parquet")
BLUT_OUT_PATH = "exports/qwen2.5_0.5b_bitlut.blut"
REF_LOGITS_PATH = "results/ref_logits.npz"
PTQ_RESULTS_PATH = "results/ptq_ablation.json"

ALPHA_2B = 0.9815
BETA_2B  = 0.5285
LEVELS_2B = torch.tensor([-(ALPHA_2B + BETA_2B), -(ALPHA_2B - BETA_2B),
                          +(ALPHA_2B - BETA_2B), +(ALPHA_2B + BETA_2B)], dtype=torch.float32)

GROUP_SIZE = 64
EMB_GROUP_SIZE = 128
EMB_CORE_VOCAB = 65536   # Core 65,536 tokens (1024 * 64) in 4-bit; tail 86,400 (1350 * 64) in 2-bit
CALIB_SAMPLES = 32
CALIB_SEQ_LEN = 256

def load_calib_data(tokenizer, n_samples=CALIB_SAMPLES, seq_len=CALIB_SEQ_LEN):
    df = pd.read_parquet(WT_TRAIN_PATH)
    text = "\n\n".join([t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 0])
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    samples = []
    stride = max(seq_len, len(enc) // (n_samples + 1))
    for i in range(n_samples):
        start = i * stride
        if start + seq_len <= len(enc):
            samples.append(enc[start : start + seq_len].unsqueeze(0))
    return samples

def fit_asym_lloyd_max_2bit_group(Wg, h_weights=None, n_iter=5):
    """
    Fit Hessian-weighted asymmetric 2-bit Lloyd-Max per row of Wg [M, G]:
      min_{s, z} sum_j h_j * (w_j - (z + s * c_j))^2,  c_j in LEVELS_2B
      s stored as FP16, z_q stored as INT8 where z = z_q * (s / 32.0).
    """
    if h_weights is None:
        hw = torch.full((1, Wg.shape[1]), 1.0 / Wg.shape[1], dtype=torch.float32)
    else:
        hw = h_weights.clamp(min=1e-8).unsqueeze(0)
        hw = hw / hw.sum(dim=1, keepdim=True)
    w_mean = (Wg * hw).sum(dim=1)
    Wc = Wg - w_mean.unsqueeze(1)
    s = (Wc.pow(2) * hw).sum(dim=1).sqrt().clamp(min=1e-6)
    z = w_mean.clone()
    levels = LEVELS_2B
    thresh_hi = 0.5 * (levels[2] + levels[3])

    for _ in range(n_iter):
        wn = (Wg - z.unsqueeze(1)) / s.unsqueeze(1)
        pos = (wn >= 0.0)
        outer = (wn.abs() >= thresh_hi)
        idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1))
        c = levels[idx]
        c_mean = (c * hw).sum(dim=1)
        cc = (((c - c_mean.unsqueeze(1)) ** 2) * hw).sum(dim=1).clamp(min=1e-8)
        wc = ((Wg - w_mean.unsqueeze(1)) * (c - c_mean.unsqueeze(1)) * hw).sum(dim=1)
        s = (wc / cc).clamp(min=1e-6)
        z = w_mean - s * c_mean

    s_fp16 = s.to(torch.float16)
    s_f32 = s_fp16.float()
    z_q = torch.round((z / s_f32) * 32.0).clamp(-127, 127).to(torch.int8)
    z_f32 = z_q.float() * (s_f32 / 32.0)

    wn = (Wg - z_f32.unsqueeze(1)) / s_f32.unsqueeze(1)
    pos = (wn >= 0.0)
    outer = (wn.abs() >= thresh_hi)
    q_idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1)).to(torch.uint8)
    Wq = z_f32.unsqueeze(1) + s_f32.unsqueeze(1) * levels[q_idx.long()]
    return q_idx, s_fp16, z_q, Wq

def quantize_linear_bitlut(W, H, n_salient=8, group_size=GROUP_SIZE, use_gptq=True, use_salient=True):
    M, K = W.shape
    W_work = W.detach().float().clone()

    # 1. Salient Channel Extraction (<1% input channels)
    if use_salient and n_salient > 0:
        if H is not None:
            h_diag = torch.diag(H).clamp(min=1e-8).sqrt()
        else:
            h_diag = torch.ones(K, dtype=torch.float32)
        col_norm = W_work.norm(dim=0)
        salience = h_diag * col_norm
        top_idx = torch.topk(salience, k=n_salient, largest=True).indices
        top_idx, _ = torch.sort(top_idx)
        W_work[:, top_idx] = 0.0
        sal_idx_np = top_idx.to(torch.int32).numpy().astype(np.uint16)
    else:
        n_salient = 0
        sal_idx_np = np.zeros((0,), dtype=np.uint16)
        sal_w_np = np.zeros((0, M), dtype=np.int8)
        sal_scale_np = np.zeros((0,), dtype=np.float32)
        top_idx = None

    # 2. Block-wise Dampened GPTQ + Asymmetric Lloyd-Max 2-bit
    n_groups = K // group_size
    q_idx_all = torch.zeros((M, K), dtype=torch.uint8)
    scales_all = torch.zeros((M, n_groups), dtype=torch.float16)
    zeros_all = torch.zeros((M, n_groups), dtype=torch.int8)
    W_q2 = torch.zeros((M, K), dtype=torch.float32)

    if use_gptq and H is not None:
        H_work = H.clone().float()
        if top_idx is not None:
            # Decouple salient columns in Hessian so they don't distort non-salient Cholesky
            H_work[top_idx, :] = 0.0
            H_work[:, top_idx] = 0.0
            H_work[top_idx, top_idx] = 1.0
        dead = (torch.diag(H_work) == 0)
        H_work[dead, dead] = 1.0
        W_work[:, dead] = 0.0
        damp = (0.02 if K <= 1024 else 0.05) * torch.mean(torch.diag(H_work)).clamp(min=1e-6)
        diag_idx = torch.arange(K)
        H_work[diag_idx, diag_idx] += damp
        try:
            L = torch.linalg.cholesky(H_work)
            H_inv = torch.cholesky_inverse(L)
            H_inv = torch.linalg.cholesky(H_inv, upper=True)
        except RuntimeError:
            H_work[diag_idx, diag_idx] += 10.0 * damp
            L = torch.linalg.cholesky(H_work)
            H_inv = torch.cholesky_inverse(L)
            H_inv = torch.linalg.cholesky(H_inv, upper=True)

        sal_mask = torch.zeros(K, dtype=torch.bool)
        if top_idx is not None:
            sal_mask[top_idx] = True

        levels = LEVELS_2B
        thresh_hi = 0.5 * (levels[2] + levels[3])

        for g in range(n_groups):
            i1 = g * group_size
            i2 = i1 + group_size
            W_blk = W_work[:, i1:i2].clone()
            Hinv_blk = H_inv[i1:i2, i1:i2]
            Err_blk = torch.zeros_like(W_blk)

            h_blk_diag = torch.diag(H_work)[i1:i2].clone(); h_blk_diag[sal_mask[i1:i2]] = 0.0
            _, scale_fp16, z_q, _ = fit_asym_lloyd_max_2bit_group(W_blk, h_weights=h_blk_diag, n_iter=5)
            scales_all[:, g] = scale_fp16
            zeros_all[:, g] = z_q
            scale_f32 = scale_fp16.float()
            z_f32 = z_q.float() * (scale_f32 / 32.0)

            for j in range(group_size):
                col_global = i1 + j
                w_col = W_blk[:, j]
                d = Hinv_blk[j, j].clamp(min=1e-6)
                if sal_mask[col_global]:
                    q_col_idx = torch.full((M,), 2, dtype=torch.uint8)
                    q_col_val = z_f32 + levels[2] * scale_f32
                    q_idx_all[:, col_global] = q_col_idx
                    W_q2[:, col_global] = q_col_val
                    continue
                wn = (w_col - z_f32) / scale_f32
                pos = (wn >= 0.0)
                outer = (wn.abs() >= thresh_hi)
                q_col_idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1)).to(torch.uint8)
                q_col_val = z_f32 + levels[q_col_idx.long()] * scale_f32

                q_idx_all[:, col_global] = q_col_idx
                W_q2[:, col_global] = q_col_val

                err = (w_col - q_col_val) / d
                Err_blk[:, j] = err
                if j + 1 < group_size:
                    W_blk[:, j + 1:] -= err.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0)

            if i2 < K:
                W_work[:, i2:] -= Err_blk @ H_inv[i1:i2, i2:]
    else:
        for g in range(n_groups):
            i1 = g * group_size
            i2 = i1 + group_size
            q_idx, scale_fp16, z_q, Wq = fit_asym_lloyd_max_2bit_group(W_work[:, i1:i2], n_iter=4)
            q_idx_all[:, i1:i2] = q_idx
            scales_all[:, g] = scale_fp16
            zeros_all[:, g] = z_q
            W_q2[:, i1:i2] = Wq

    if use_salient and n_salient > 0:
        residual = W.detach().float()[:, top_idx] - W_q2[:, top_idx]
        sal_max = residual.abs().amax(dim=0).clamp(min=1e-8)
        sal_scale = (sal_max / 127.0).float()
        sal_int8 = torch.round(residual / sal_scale.unsqueeze(0)).clamp(-127, 127).to(torch.int8)
        sal_recon = sal_int8.float() * sal_scale.unsqueeze(0)
        W_recon = W_q2.clone()
        W_recon[:, top_idx] += sal_recon
        sal_w_np = sal_int8.t().contiguous().numpy()
        sal_scale_np = sal_scale.numpy().astype(np.float32)
    else:
        W_recon = W_q2

    return {
        "q_idx": q_idx_all.numpy(),
        "scales": scales_all.numpy(),
        "zeros": zeros_all.numpy(),
        "salient_idx": sal_idx_np,
        "salient_w": sal_w_np,
        "salient_scale": sal_scale_np,
        "W_recon": W_recon,
    }

def quantize_embedding_tiered(W_emb, core_vocab=EMB_CORE_VOCAB, group_size=EMB_GROUP_SIZE):
    """
    Frequency-tiered tied embedding quantization:
      - Rows [0 : core_vocab] (65,536): 4-bit symmetric uniform MSE-optimal (g=128)
        Levels: {-7.5, -6.5, ..., +6.5, +7.5}, q_int in 0..15, val = (q_int - 7.5) * scale
      - Rows [core_vocab : V] (86,400): 2-bit asymmetric Lloyd-Max (g=128)
    Total bytes:
      Core 4-bit: 65536*896/2 = 28.00 MiB + scales 0.88 MiB = 28.88 MiB
      Tail 2-bit: 86400*896/4 = 18.46 MiB + scales 1.15 MiB + zeros 0.58 MiB = 20.19 MiB
      Total Embeddings = 49.07 MiB (vs 259.65 MiB FP16 -> 5.29x!)
    """
    V, D = W_emb.shape
    n_groups = D // group_size

    # Core 4-bit
    W_core = W_emb[:core_vocab].detach().float().view(core_vocab, n_groups, group_size)
    s_core = (W_core.abs().amax(dim=-1) / 7.5).clamp(min=1e-6)
    for _ in range(2):
        q = torch.round(W_core / s_core.unsqueeze(-1) - 0.5).clamp(-8, 7) + 0.5
        s_core = ((W_core * q).sum(dim=-1) / (q * q).sum(dim=-1).clamp(min=1e-8)).clamp(min=1e-6)
    s_core_f16 = s_core.to(torch.float16)
    s_core_f32 = s_core_f16.float()
    q_core_int = (torch.round(W_core / s_core_f32.unsqueeze(-1) - 0.5).clamp(-8, 7).to(torch.int32) + 8).to(torch.uint8)
    W_core_recon = ((q_core_int.float() - 7.5) * s_core_f32.unsqueeze(-1)).view(core_vocab, D)

    # Tail 2-bit asymmetric Lloyd-Max
    n_tail = V - core_vocab
    W_tail = W_emb[core_vocab:].detach().float()
    q_tail_all = torch.zeros((n_tail, D), dtype=torch.uint8)
    s_tail_all = torch.zeros((n_tail, n_groups), dtype=torch.float16)
    z_tail_all = torch.zeros((n_tail, n_groups), dtype=torch.int8)
    W_tail_recon = torch.zeros((n_tail, D), dtype=torch.float32)
    for g in range(n_groups):
        i1, i2 = g * group_size, (g + 1) * group_size
        q_i, s_i, z_i, wq = fit_asym_lloyd_max_2bit_group(W_tail[:, i1:i2], n_iter=3)
        q_tail_all[:, i1:i2] = q_i
        s_tail_all[:, g] = s_i
        z_tail_all[:, g] = z_i
        W_tail_recon[:, i1:i2] = wq

    W_recon = torch.cat([W_core_recon, W_tail_recon], dim=0)
    return (
        q_core_int.view(core_vocab, D).numpy(), s_core_f16.numpy(),
        q_tail_all.numpy(), s_tail_all.numpy(), z_tail_all.numpy(),
        W_recon
    )

def pack_2bit_tmac(q_idx, scales, zeros, group_size=64):
    M, K = q_idx.shape
    n_mt = M // 64
    n_g = K // group_size
    kq_per_g = group_size // 4
    q = q_idx.reshape(n_mt, 64, n_g, kq_per_g, 4)
    b0 = (q & 1).astype(np.uint8)
    b1 = ((q >> 1) & 1).astype(np.uint8)
    nib0 = b0[..., 0] | (b0[..., 1] << 1) | (b0[..., 2] << 2) | (b0[..., 3] << 3)
    nib1 = b1[..., 0] | (b1[..., 1] << 1) | (b1[..., 2] << 2) | (b1[..., 3] << 3)
    packed = np.ascontiguousarray(((nib1 << 4) | nib0).transpose(0, 2, 3, 1))
    scales_t = np.ascontiguousarray(scales.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    zeros_t = np.ascontiguousarray(zeros.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    return packed, scales_t, zeros_t

def pack_4bit_tmac(q_idx, scales, group_size=128):
    """
    Pack [V, D] uint8 (values 0..15: b3,b2,b1,b0) into AVX-512 64B-aligned T-MAC layout:
      p01: [n_mt, n_g, 32, 64] bytes (b1_nib << 4 | b0_nib)
      p23: [n_mt, n_g, 32, 64] bytes (b3_nib << 4 | b2_nib)
      scales: [n_mt, n_g, 64] fp16
    Exact value: scale * (4*(2*b3-1) + 2*(2*b2-1) + 1*(2*b1-1) + 0.5*(2*b0-1)) = scale * (q - 7.5)!
    """
    V, D = q_idx.shape
    n_mt = V // 64
    n_g = D // group_size
    kq_per_g = group_size // 4
    q = q_idx.reshape(n_mt, 64, n_g, kq_per_g, 4)
    b0 = (q & 1).astype(np.uint8)
    b1 = ((q >> 1) & 1).astype(np.uint8)
    b2 = ((q >> 2) & 1).astype(np.uint8)
    b3 = ((q >> 3) & 1).astype(np.uint8)
    nib0 = b0[..., 0] | (b0[..., 1] << 1) | (b0[..., 2] << 2) | (b0[..., 3] << 3)
    nib1 = b1[..., 0] | (b1[..., 1] << 1) | (b1[..., 2] << 2) | (b1[..., 3] << 3)
    nib2 = b2[..., 0] | (b2[..., 1] << 1) | (b2[..., 2] << 2) | (b2[..., 3] << 3)
    nib3 = b3[..., 0] | (b3[..., 1] << 1) | (b3[..., 2] << 2) | (b3[..., 3] << 3)
    p01 = np.ascontiguousarray(((nib1 << 4) | nib0).transpose(0, 2, 3, 1))
    p23 = np.ascontiguousarray(((nib3 << 4) | nib2).transpose(0, 2, 3, 1))
    scales_t = np.ascontiguousarray(scales.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    return p01, p23, scales_t

def write_blut_file(out_path, model, quant_layers, emb_data):
    """Serialize complete quantized Qwen2.5-0.5B model to 64B-aligned .blut v2 binary."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cfg = model.config
    c_p01, c_p23, c_scales, t_p01, t_scales, t_zeros = emb_data
    with open(out_path, "wb") as f:
        header = struct.pack(
            "<4sIIIIIIIIIIffff",
            b"BLUT", 2,                # version 2: asymmetric 2-bit + tiered 4b/2b emb
            cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size,
            GROUP_SIZE, EMB_GROUP_SIZE, EMB_CORE_VOCAB,
            float(getattr(cfg, "rope_theta", 1000000.0)), float(cfg.rms_norm_eps),
            float(ALPHA_2B), float(BETA_2B),
        )
        assert len(header) <= 64
        f.write(header + b"\x00" * (64 - len(header)))
        # Final RMSNorm weight [hidden_size] float32 (896*4 = 3584, multiple of 64)
        f.write(model.model.norm.weight.detach().float().numpy().tobytes())

        # Tiered Tied Embeddings (already 64B-aligned)
        f.write(c_p01.tobytes())
        f.write(c_p23.tobytes())
        f.write(c_scales.tobytes())
        f.write(t_p01.tobytes())
        f.write(t_scales.tobytes())
        f.write(t_zeros.tobytes())

        proj_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        for l_idx in range(cfg.num_hidden_layers):
            layer = model.model.layers[l_idx]
            f.write(layer.input_layernorm.weight.detach().float().numpy().tobytes())
            f.write(layer.post_attention_layernorm.weight.detach().float().numpy().tobytes())
            f.write(layer.self_attn.q_proj.bias.detach().float().numpy().tobytes())
            f.write(layer.self_attn.k_proj.bias.detach().float().numpy().tobytes())
            f.write(layer.self_attn.v_proj.bias.detach().float().numpy().tobytes())

            for pname in proj_names:
                qdata = quant_layers[l_idx][pname]
                packed, scales_t, zeros_t = pack_2bit_tmac(qdata["q_idx"], qdata["scales"], qdata["zeros"], GROUP_SIZE)
                n_sal = len(qdata["salient_idx"])
                f.write(struct.pack("<IIII", n_sal, packed.shape[0], packed.shape[1], 0))
                pos = f.tell()
                pad = (64 - (pos % 64)) % 64
                if pad:
                    f.write(b"\x00" * pad)
                f.write(packed.tobytes())
                f.write(scales_t.tobytes())
                f.write(zeros_t.tobytes())
                if n_sal > 0:
                    f.write(qdata["salient_idx"].tobytes())
                    f.write(qdata["salient_scale"].tobytes())
                    pos = f.tell()
                    pad = (64 - (pos % 64)) % 64
                    if pad:
                        f.write(b"\x00" * pad)
                    f.write(qdata["salient_w"].tobytes())

    size_bytes = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {size_bytes / (1024*1024):.2f} MiB ({size_bytes:,} bytes)", flush=True)
    return size_bytes

@torch.no_grad()
def run_streaming_ptq(model, calib_samples, use_gptq=True, use_salient=True, quant_emb=True, export_blut=True):
    t0 = time.perf_counter()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    H_dim = cfg.hidden_size

    # Step 1: Collect clean FP32 calibration embeddings BEFORE quantizing embeddings
    need_calib = use_gptq or use_salient
    if need_calib:
        n_samples = len(calib_samples)
        seq_len = calib_samples[0].shape[1]
        inps = torch.zeros((n_samples, seq_len, H_dim), dtype=torch.float32)
        for i, inp_ids in enumerate(calib_samples):
            inps[i] = model.model.embed_tokens(inp_ids)[0].float()
        position_ids = torch.arange(seq_len).unsqueeze(0)
        rotary_emb = model.model.rotary_emb
        bs = 4
        pos_emb_bs = rotary_emb(inps[:bs], position_ids.expand(bs, -1))

    # Step 2: Layer-by-layer streaming quantization of all 24 transformer blocks
    quant_layers = [{} for _ in range(n_layers)]
    proj_map = [
        ("q_proj", lambda l: l.self_attn.q_proj, 8),
        ("k_proj", lambda l: l.self_attn.k_proj, 8),
        ("v_proj", lambda l: l.self_attn.v_proj, 8),
        ("o_proj", lambda l: l.self_attn.o_proj, 8),
        ("gate_proj", lambda l: l.mlp.gate_proj, 8),
        ("up_proj", lambda l: l.mlp.up_proj, 8),
        ("down_proj", lambda l: l.mlp.down_proj, 36),
    ]

    for l_idx in range(n_layers):
        tl = time.perf_counter()
        layer = model.model.layers[l_idx]

        hessians = {}
        counts = {}
        if need_calib:
            hooks = []
            def make_hook(name):
                def hook_fn(mod, inp, out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if name not in hessians:
                        hessians[name] = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float32)
                        counts[name] = 0
                    hessians[name].addmm_(x.t(), x)
                    counts[name] += x.shape[0]
                return hook_fn
            for pname, getter, _ in proj_map:
                hooks.append(getter(layer).register_forward_hook(make_hook(pname)))
            for i in range(0, n_samples, bs):
                b_in = inps[i:i+bs]
                _ = layer(b_in, position_embeddings=pos_emb_bs, position_ids=position_ids.expand(b_in.shape[0], -1), use_cache=False)
            for h in hooks:
                h.remove()
            for pname in hessians:
                hessians[pname] /= max(counts[pname], 1)

        layer_mse = []
        for pname, getter, n_sal in proj_map:
            mod = getter(layer)
            H = hessians.get(pname, None)
            qres = quantize_linear_bitlut(
                mod.weight.data, H,
                n_salient=(n_sal if use_salient else 0),
                group_size=GROUP_SIZE,
                use_gptq=use_gptq,
                use_salient=use_salient,
            )
            rel_err = (mod.weight.data.float() - qres["W_recon"]).norm() / mod.weight.data.float().norm()
            layer_mse.append(rel_err.item())
            mod.weight.data.copy_(qres["W_recon"])
            if export_blut:
                del qres["W_recon"]
                quant_layers[l_idx][pname] = qres
            else:
                del qres

        del hessians, counts
        if need_calib and l_idx < n_layers - 1:
            outs = torch.zeros_like(inps)
            for i in range(0, n_samples, bs):
                b_in = inps[i:i+bs]
                o = layer(b_in, position_embeddings=pos_emb_bs, position_ids=position_ids.expand(b_in.shape[0], -1), use_cache=False)
                outs[i:i+bs] = o[0] if isinstance(o, tuple) else o
            inps = outs
            del outs
        gc.collect()

        if (l_idx + 1) % 6 == 0 or l_idx == 0 or l_idx == n_layers - 1:
            rss, hwm = get_rss_mb()
            print(f"  Layer {l_idx+1:2d}/{n_layers} | avg_rel_err={np.mean(layer_mse):.4f} | {time.perf_counter()-tl:.1f}s | RSS={rss:.0f}MB", flush=True)

    if need_calib:
        del inps
    gc.collect()

    # Step 3: Quantize tied embeddings (tiered 4-bit core + 2-bit tail)
    emb_data = None
    if quant_emb:
        print("  Quantizing tied embed_tokens/lm_head (4-bit core 65K + 2-bit tail 86K, g=128)...", flush=True)
        q_c, s_c, q_t, s_t, z_t, W_emb_recon = quantize_embedding_tiered(
            model.model.embed_tokens.weight, EMB_CORE_VOCAB, EMB_GROUP_SIZE
        )
        model.model.embed_tokens.weight.data.copy_(W_emb_recon)
        if export_blut:
            c_p01, c_p23, c_scales = pack_4bit_tmac(q_c, s_c, EMB_GROUP_SIZE)
            t_p01, t_scales, t_zeros = pack_2bit_tmac(q_t, s_t, z_t, EMB_GROUP_SIZE)
            emb_data = (c_p01, c_p23, c_scales, t_p01, t_scales, t_zeros)
        del q_c, s_c, q_t, s_t, z_t, W_emb_recon
        gc.collect()

    print(f"  Streaming PTQ finished in {time.perf_counter()-t0:.1f}s.", flush=True)
    return quant_layers, emb_data

def load_or_init_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "ablation"], default="full")
    args = parser.parse_args()

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    wt_chunks = load_wikitext2_chunks(tokenizer, SEQ_LEN, WT_MAX_CHUNKS)
    calib_samples = load_calib_data(tokenizer, CALIB_SAMPLES, CALIB_SEQ_LEN)
    ablation = load_or_init_json(PTQ_RESULTS_PATH)

    if args.mode == "full":
        print("\n=== Full BitLUT-PTQ v2 (Asym 2-bit Lloyd-Max + 0.81% INT8 Salient + Dampened GPTQ + Tiered 4b/2b Emb) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
        model.eval()
        quant_layers, emb_data = run_streaming_ptq(
            model, calib_samples, use_gptq=True, use_salient=True, quant_emb=True, export_blut=True
        )
        blut_bytes = write_blut_file(BLUT_OUT_PATH, model, quant_layers, emb_data)
        del quant_layers, emb_data
        gc.collect()

        # Save C++ alignment reference logits
        test_prompt = "The theory of relativity was developed by"
        test_ids = tokenizer(test_prompt, return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            ref_out = model(test_ids, use_cache=True)
            ref_logits_0 = ref_out.logits[0, -1, :].float().numpy()
            next_id = int(ref_logits_0.argmax())
            ref_out_1 = model(torch.tensor([[next_id]]), past_key_values=ref_out.past_key_values, use_cache=True)
            ref_logits_1 = ref_out_1.logits[0, -1, :].float().numpy()
        np.savez(
            REF_LOGITS_PATH,
            prompt_ids=test_ids[0].numpy().astype(np.int32),
            logits_step0=ref_logits_0,
            next_id_step0=np.array([next_id], dtype=np.int32),
            logits_step1=ref_logits_1,
        )
        print(f"Saved C++ alignment reference logits (prompt_ids={test_ids[0].tolist()}, next_id={next_id}='{tokenizer.decode([next_id])}')", flush=True)

        bitlut_ppl, wt_tokens = eval_wikitext2_ppl(model, wt_chunks, label="BitLUT-PTQ-v2")
        bitlut_arc_acc, bitlut_arc_c, bitlut_arc_t = eval_arc_easy(model, tokenizer, ARC_NUM_SAMPLES, label="BitLUT-PTQ-v2")

        fp16_bytes = os.path.getsize(os.path.join(MODEL_DIR, "model.safetensors"))
        fp32_bytes = 494032768 * 4
        ablation["bitlut_v1_symmetric"] = ablation.get("bitlut_full", {})
        ablation["bitlut_full"] = {
            "blut_size_bytes": blut_bytes,
            "blut_size_mib": round(blut_bytes / (1024 * 1024), 2),
            "compression_vs_fp16": round(fp16_bytes / blut_bytes, 2),
            "compression_vs_fp32": round(fp32_bytes / blut_bytes, 2),
            "wikitext2_ppl": bitlut_ppl,
            "wikitext2_tokens": wt_tokens,
            "arc_easy_acc": bitlut_arc_acc,
            "arc_easy_correct": bitlut_arc_c,
            "arc_easy_total": bitlut_arc_t,
        }
        with open(PTQ_RESULTS_PATH, "w") as f:
            json.dump(ablation, f, indent=2)
        print("\n=== Full BitLUT-PTQ v2 Saved! ===", flush=True)
        print(json.dumps(ablation["bitlut_full"], indent=2), flush=True)

    elif args.mode == "ablation":
        print("\n=== [Ablation 1/2] Asym Lloyd-Max 2-bit Only (g=64) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
        model.eval()
        run_streaming_ptq(model, calib_samples, use_gptq=False, use_salient=False, quant_emb=False, export_blut=False)
        ppl_lm, _ = eval_wikitext2_ppl(model, wt_chunks[:16], label="Asym-LloydMax-2bit")
        ablation["asym_lloyd_max_2bit_only"] = {"wikitext2_ppl_16chunks": ppl_lm}
        with open(PTQ_RESULTS_PATH, "w") as f:
            json.dump(ablation, f, indent=2)
        del model
        gc.collect()

        print("\n=== [Ablation 2/2] Asym Lloyd-Max 2-bit + Salient 0.81% INT8 (no GPTQ) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
        model.eval()
        run_streaming_ptq(model, calib_samples, use_gptq=False, use_salient=True, quant_emb=False, export_blut=False)
        ppl_sal, _ = eval_wikitext2_ppl(model, wt_chunks[:16], label="Asym-LloydMax+Salient")
        ablation["asym_lloyd_max_plus_salient"] = {"wikitext2_ppl_16chunks": ppl_sal}
        with open(PTQ_RESULTS_PATH, "w") as f:
            json.dump(ablation, f, indent=2)
        print("\n=== Ablations Saved! ===", flush=True)
        print(json.dumps(ablation, indent=2), flush=True)

if __name__ == "__main__":
    main()
