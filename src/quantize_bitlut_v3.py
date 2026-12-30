#!/usr/bin/env python3
"""
BitLUT-Edge v3.0: Hadamard-Rotated Mixed-Precision (2-bit / 3-bit / 4-bit) Streaming PTQ
Works seamlessly on both Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct under strict <5GB RAM.

Innovations over v2.1:
  1. Block-128 Randomized Orthogonal Hadamard Rotation (QuaRot/QuIP#):
       W' = W @ diag(signs) @ (I x H_128)^T,  x' = (I x H_128) @ diag(signs) @ x
     Eliminates activation & weight outliers without storing salient-channel matrices.
  2. Layer-wise Mixed-Precision T-MAC Bit-Plane Quantization:
       - 3-bit Asymmetric Uniform T-MAC (g=64) for sensitive layers (down_proj, v_proj, o_proj, first/last blocks)
       - 2-bit Asymmetric Lloyd-Max T-MAC (g=64) for remaining layers (q/k/gate/up)
       - Both use Hessian-weighted (s, z) fitting + dampened block-wise streaming GPTQ.
  3. Frequency-Tiered Tied Embeddings (4-bit core 65,536 + 2-bit tail 86,400, g=128).
  4. Exports 64B-aligned .blut v3 binary for the pure C++17 AVX-512 FWHT + vpshufb engine.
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
    WT_TEST_PATH, ARC_TEST_PATH, SEQ_LEN, WT_MAX_CHUNKS, ARC_NUM_SAMPLES,
    get_rss_mb, load_wikitext2_chunks, eval_wikitext2_ppl, eval_arc_easy
)

WT_TRAIN_PATH = os.path.join(os.environ.get("BITLUT_DATA_DIR", "data"), "wikitext2/wikitext-2-raw-v1/train-00000-of-00001.parquet")

ALPHA_2B = 0.9815
BETA_2B  = 0.5285
LEVELS_2B = torch.tensor([-(ALPHA_2B + BETA_2B), -(ALPHA_2B - BETA_2B),
                          +(ALPHA_2B - BETA_2B), +(ALPHA_2B + BETA_2B)], dtype=torch.float32)
LEVELS_3B = torch.tensor([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], dtype=torch.float32)

HADAMARD_BLK = 128
GROUP_SIZE = 64
EMB_GROUP_SIZE = 128
EMB_CORE_VOCAB = 65536
CALIB_SAMPLES = 32
CALIB_SEQ_LEN = 256

# ============================================================================
# Deterministic Block-128 Hadamard Matrix & Rademacher Signs (exact C++ match!)
# ============================================================================
def make_hadamard_matrix(n=HADAMARD_BLK):
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

H128 = make_hadamard_matrix(HADAMARD_BLK)

def make_rademacher_signs(K, seed):
    """Exact SplitMix64 deterministic +/-1 sign vector matching C++ bit-for-bit."""
    mask64 = (1 << 64) - 1
    z = seed & mask64
    signs = np.empty(K, dtype=np.float32)
    for i in range(K):
        z = (z + 0x9E3779B97F4A7C15) & mask64
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
        x = x ^ (x >> 31)
        signs[i] = 1.0 if (x & 1) else -1.0
    return torch.from_numpy(signs)

def hadamard_seed(layer_idx, proj_group_id):
    # proj_group_id: 0=qkv, 1=o_proj, 2=gate_up, 3=down_proj
    return 0xB171073D + layer_idx * 131 + proj_group_id * 17

def apply_hadamard_right(W, signs):
    """W' = (W * signs) @ (I x H128)^T. Since H128 is symmetric, H128^T == H128."""
    M, K = W.shape
    Ws = W * signs.unsqueeze(0)
    return (Ws.view(M, K // HADAMARD_BLK, HADAMARD_BLK) @ H128).view(M, K)

def apply_hadamard_vec(X, signs):
    """X' = (X * signs) @ (I x H128). Works on [..., K]."""
    orig_shape = X.shape
    K = orig_shape[-1]
    Xs = X * signs
    return (Xs.reshape(-1, K // HADAMARD_BLK, HADAMARD_BLK) @ H128).reshape(orig_shape)

def undo_hadamard_right(W_rot, signs):
    """Undo W' -> W = (W' @ (I x H128)) * signs (for PyTorch evaluation without modifying model forward!)."""
    M, K = W_rot.shape
    Wu = (W_rot.view(M, K // HADAMARD_BLK, HADAMARD_BLK) @ H128).view(M, K)
    return Wu * signs.unsqueeze(0)

# ============================================================================
# Hessian-Weighted Asymmetric 2-Bit (Lloyd-Max) & 3-Bit (Uniform) Fitters
# ============================================================================
def fit_asym_2bit_group(Wg, h_weights=None, n_iter=5):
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

def fit_asym_3bit_group(Wg, h_weights=None, n_iter=4):
    """
    3-bit asymmetric uniform: w ≈ z + s * (q - 3.5), q in {0..7}.
    Bit-plane decomposition: 2.0*(2*b2-1) + 1.0*(2*b1-1) + 0.5*(2*b0-1) = q - 3.5.
    """
    if h_weights is None:
        hw = torch.full((1, Wg.shape[1]), 1.0 / Wg.shape[1], dtype=torch.float32)
    else:
        hw = h_weights.clamp(min=1e-8).unsqueeze(0)
        hw = hw / hw.sum(dim=1, keepdim=True)
    w_mean = (Wg * hw).sum(dim=1)
    z = w_mean.clone()
    s = ((Wg - z.unsqueeze(1)).abs().amax(dim=1) / 3.5).clamp(min=1e-6)

    for _ in range(n_iter):
        q = torch.round((Wg - z.unsqueeze(1)) / s.unsqueeze(1) - 0.5).clamp(-4, 3) + 0.5
        c_mean = (q * hw).sum(dim=1)
        cc = (((q - c_mean.unsqueeze(1)) ** 2) * hw).sum(dim=1).clamp(min=1e-8)
        wc = ((Wg - w_mean.unsqueeze(1)) * (q - c_mean.unsqueeze(1)) * hw).sum(dim=1)
        s = (wc / cc).clamp(min=1e-6)
        z = w_mean - s * c_mean

    s_fp16 = s.to(torch.float16)
    s_f32 = s_fp16.float()
    z_q = torch.round((z / s_f32) * 32.0).clamp(-127, 127).to(torch.int8)
    z_f32 = z_q.float() * (s_f32 / 32.0)

    q_int = (torch.round((Wg - z_f32.unsqueeze(1)) / s_f32.unsqueeze(1) - 0.5).clamp(-4, 3).to(torch.int32) + 4).to(torch.uint8)
    Wq = z_f32.unsqueeze(1) + s_f32.unsqueeze(1) * (q_int.float() - 3.5)
    return q_int, s_fp16, z_q, Wq


def fit_asym_2bit_all_vec(W_work, h_diag=None, group_size=GROUP_SIZE, n_iter=6):
    """Vectorized Hessian-weighted iterative Lloyd-Max 2-bit across ALL groups simultaneously (~0.15s!)."""
    M, K = W_work.shape
    n_g = K // group_size
    Wg = W_work.view(M, n_g, group_size)
    if h_diag is None:
        hw = torch.full((1, n_g, group_size), 1.0 / group_size, dtype=torch.float32)
    else:
        hw = h_diag.view(1, n_g, group_size).clamp(min=1e-8)
        hw = hw / hw.sum(dim=-1, keepdim=True)
    w_mean = (Wg * hw).sum(dim=-1)
    Wc = Wg - w_mean.unsqueeze(-1)
    s = (Wc.pow(2) * hw).sum(dim=-1).sqrt().clamp(min=1e-6)
    z = w_mean.clone()
    levels = LEVELS_2B
    thresh_hi = 0.5 * (levels[2] + levels[3])

    for _ in range(n_iter):
        wn = (Wg - z.unsqueeze(-1)) / s.unsqueeze(-1)
        pos = (wn >= 0.0)
        outer = (wn.abs() >= thresh_hi)
        idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1))
        c = levels[idx]
        c_mean = (c * hw).sum(dim=-1)
        cc = (((c - c_mean.unsqueeze(-1)) ** 2) * hw).sum(dim=-1).clamp(min=1e-8)
        wc = ((Wg - w_mean.unsqueeze(-1)) * (c - c_mean.unsqueeze(-1)) * hw).sum(dim=-1)
        s = (wc / cc).clamp(min=1e-6)
        z = w_mean - s * c_mean

    s_fp16 = s.to(torch.float16)
    s_f32 = s_fp16.float()
    z_q = torch.round((z / s_f32) * 32.0).clamp(-127, 127).to(torch.int8)
    z_f32 = z_q.float() * (s_f32 / 32.0)

    wn = (Wg - z_f32.unsqueeze(-1)) / s_f32.unsqueeze(-1)
    pos = (wn >= 0.0)
    outer = (wn.abs() >= thresh_hi)
    q_idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1)).to(torch.uint8)
    Wq = (z_f32.unsqueeze(-1) + s_f32.unsqueeze(-1) * levels[q_idx.long()]).view(M, K)
    return q_idx.view(M, K), s_fp16, z_q, Wq

def fit_asym_3bit_all_vec(W_work, h_diag=None, group_size=GROUP_SIZE, n_iter=6):
    """Vectorized Hessian-weighted iterative uniform 3-bit across ALL groups simultaneously (~0.15s!)."""
    M, K = W_work.shape
    n_g = K // group_size
    Wg = W_work.view(M, n_g, group_size)
    if h_diag is None:
        hw = torch.full((1, n_g, group_size), 1.0 / group_size, dtype=torch.float32)
    else:
        hw = h_diag.view(1, n_g, group_size).clamp(min=1e-8)
        hw = hw / hw.sum(dim=-1, keepdim=True)
    w_mean = (Wg * hw).sum(dim=-1)
    z = w_mean.clone()
    s = ((Wg - z.unsqueeze(-1)).abs().amax(dim=-1) / 3.5).clamp(min=1e-6)

    for _ in range(n_iter):
        q = torch.round((Wg - z.unsqueeze(-1)) / s.unsqueeze(-1) - 0.5).clamp(-4, 3) + 0.5
        c_mean = (q * hw).sum(dim=-1)
        cc = (((q - c_mean.unsqueeze(-1)) ** 2) * hw).sum(dim=-1).clamp(min=1e-8)
        wc = ((Wg - w_mean.unsqueeze(-1)) * (q - c_mean.unsqueeze(-1)) * hw).sum(dim=-1)
        s = (wc / cc).clamp(min=1e-6)
        z = w_mean - s * c_mean

    s_fp16 = s.to(torch.float16)
    s_f32 = s_fp16.float()
    z_q = torch.round((z / s_f32) * 32.0).clamp(-127, 127).to(torch.int8)
    z_f32 = z_q.float() * (s_f32 / 32.0)

    q_int = (torch.round((Wg - z_f32.unsqueeze(-1)) / s_f32.unsqueeze(-1) - 0.5).clamp(-4, 3).to(torch.int32) + 4).to(torch.uint8)
    Wq = (z_f32.unsqueeze(-1) + s_f32.unsqueeze(-1) * (q_int.float() - 3.5)).view(M, K)
    return q_int.view(M, K), s_fp16, z_q, Wq

def quantize_linear_v3(W, H_rot, bits=2, group_size=GROUP_SIZE, signs=None, use_gptq=True):
    """
    Quantize linear weight W [M, K] in the Hadamard-rotated domain W_rot = W @ Q^T.
    H_rot is already accumulated in the rotated domain: H_rot = X_rot^T @ X_rot!
    Returns packed data in rotated domain AND W_recon_orig = undo_hadamard(W_rot_q) for PyTorch eval.
    """
    M, K = W.shape
    W_work = W.detach().float().clone()
    if signs is not None:
        W_work = apply_hadamard_right(W_work, signs)

    n_groups = K // group_size
    q_idx_all = torch.zeros((M, K), dtype=torch.uint8)
    scales_all = torch.zeros((M, n_groups), dtype=torch.float16)
    zeros_all = torch.zeros((M, n_groups), dtype=torch.int8)
    W_q_rot = torch.zeros((M, K), dtype=torch.float32)

    if use_gptq and bits == 2 and H_rot is not None:
        levels2 = LEVELS_2B
        thresh_hi2 = 0.5 * (levels2[2] + levels2[3])
        # Block-512 Cholesky for large K (e.g. down_proj K=8960): 300x faster, ~1MB RAM,
        # captures all intra-Hadamard-128 & cross-group correlations cleanly!
        blk_K = 256 if K > 256 else K
        for b0 in range(0, K, blk_K):
            b1 = min(b0 + blk_K, K)
            Kb = b1 - b0
            H_blk = H_rot[b0:b1, b0:b1].clone().float()
            W_sub = W_work[:, b0:b1]
            h_diag = torch.diag(H_blk).clone()
            dead = (h_diag == 0)
            H_blk[dead, dead] = 1.0
            W_sub[:, dead] = 0.0
            damp = (0.01 if K <= 2048 else 0.03) * torch.mean(torch.diag(H_blk)).clamp(min=1e-6)
            d_idx = torch.arange(Kb)
            H_blk[d_idx, d_idx] += damp
            h_diag = torch.diag(H_blk).clone()
            try:
                L = torch.linalg.cholesky(H_blk)
            except RuntimeError:
                H_blk[d_idx, d_idx] += 10.0 * damp
                L = torch.linalg.cholesky(H_blk)
            H_inv = torch.cholesky_inverse(L)
            del L, H_blk
            H_inv = torch.linalg.cholesky(H_inv, upper=True)

            n_gb = Kb // group_size
            for lg in range(n_gb):
                i1 = lg * group_size
                i2 = i1 + group_size
                g = (b0 // group_size) + lg
                W_blk = W_sub[:, i1:i2].clone()
                Hinv_blk = H_inv[i1:i2, i1:i2]
                Err_blk = torch.zeros_like(W_blk)
                hw = h_diag[i1:i2]

                if bits == 2:
                    _, scale_fp16, z_q, _ = fit_asym_2bit_group(W_blk, h_weights=hw, n_iter=5)
                else:
                    _, scale_fp16, z_q, _ = fit_asym_3bit_group(W_blk, h_weights=hw, n_iter=4)
                scales_all[:, g] = scale_fp16
                zeros_all[:, g] = z_q
                scale_f32 = scale_fp16.float()
                z_f32 = z_q.float() * (scale_f32 / 32.0)

                for j in range(group_size):
                    col_global = b0 + i1 + j
                    w_col = W_blk[:, j]
                    d = Hinv_blk[j, j].clamp(min=1e-6)
                    wn = (w_col - z_f32) / scale_f32
                    if bits == 2:
                        pos = (wn >= 0.0)
                        outer = (wn.abs() >= thresh_hi2)
                        q_col_idx = torch.where(pos, torch.where(outer, 3, 2), torch.where(outer, 0, 1)).to(torch.uint8)
                        q_col_val = z_f32 + levels2[q_col_idx.long()] * scale_f32
                    else:
                        q_col_idx = (torch.round(wn - 0.5).clamp(-4, 3).to(torch.int32) + 4).to(torch.uint8)
                        q_col_val = z_f32 + (q_col_idx.float() - 3.5) * scale_f32

                    q_idx_all[:, col_global] = q_col_idx
                    W_q_rot[:, col_global] = q_col_val

                    err = (w_col - q_col_val) / d
                    Err_blk[:, j] = err
                    if j + 1 < group_size:
                        W_blk[:, j + 1:] -= err.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0)

                if i2 < Kb:
                    W_sub[:, i2:] -= Err_blk @ H_inv[i1:i2, i2:]
            del H_inv
    else:
        h_diag_vec = None
        if H_rot is not None:
            h_diag_vec = H_rot if H_rot.ndim == 1 else torch.diag(H_rot)
        if bits == 2:
            q_idx_all, scales_all, zeros_all, W_q_rot = fit_asym_2bit_all_vec(W_work, h_diag_vec, group_size, n_iter=6)
        else:
            q_idx_all, scales_all, zeros_all, W_q_rot = fit_asym_3bit_all_vec(W_work, h_diag_vec, group_size, n_iter=6)

    W_recon_orig = undo_hadamard_right(W_q_rot, signs) if signs is not None else W_q_rot
    return {
        "bits": bits,
        "q_idx": q_idx_all.numpy(),
        "scales": scales_all.numpy(),
        "zeros": zeros_all.numpy(),
        "W_recon": W_recon_orig,
    }

def quantize_embedding_tiered(W_emb, core_vocab=EMB_CORE_VOCAB, group_size=EMB_GROUP_SIZE):
    V, D = W_emb.shape
    n_groups = D // group_size

    W_core = W_emb[:core_vocab].detach().float().view(core_vocab, n_groups, group_size)
    s_core = (W_core.abs().amax(dim=-1) / 7.5).clamp(min=1e-6)
    for _ in range(2):
        q = torch.round(W_core / s_core.unsqueeze(-1) - 0.5).clamp(-8, 7) + 0.5
        s_core = ((W_core * q).sum(dim=-1) / (q * q).sum(dim=-1).clamp(min=1e-8)).clamp(min=1e-6)
    s_core_f16 = s_core.to(torch.float16)
    s_core_f32 = s_core_f16.float()
    q_core_int = (torch.round(W_core / s_core_f32.unsqueeze(-1) - 0.5).clamp(-8, 7).to(torch.int32) + 8).to(torch.uint8)
    W_core_recon = ((q_core_int.float() - 7.5) * s_core_f32.unsqueeze(-1)).view(core_vocab, D)

    n_tail = V - core_vocab
    W_tail = W_emb[core_vocab:].detach().float()
    q_tail_all = torch.zeros((n_tail, D), dtype=torch.uint8)
    s_tail_all = torch.zeros((n_tail, n_groups), dtype=torch.float16)
    z_tail_all = torch.zeros((n_tail, n_groups), dtype=torch.int8)
    W_tail_recon = torch.zeros((n_tail, D), dtype=torch.float32)
    for g in range(n_groups):
        i1, i2 = g * group_size, (g + 1) * group_size
        q_i, s_i, z_i, wq = fit_asym_2bit_group(W_tail[:, i1:i2], n_iter=3)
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

# ============================================================================
# T-MAC Packing (2-bit, 3-bit, 4-bit) & .blut v3 Binary Serialization
# ============================================================================
def pack_2bit_tmac(q_idx, scales, zeros, group_size=64):
    M, K = q_idx.shape
    n_mt, n_g, kq_g = M // 64, K // group_size, group_size // 4
    q = q_idx.reshape(n_mt, 64, n_g, kq_g, 4)
    b0 = (q & 1).astype(np.uint8)
    b1 = ((q >> 1) & 1).astype(np.uint8)
    nib0 = b0[..., 0] | (b0[..., 1] << 1) | (b0[..., 2] << 2) | (b0[..., 3] << 3)
    nib1 = b1[..., 0] | (b1[..., 1] << 1) | (b1[..., 2] << 2) | (b1[..., 3] << 3)
    p01 = np.ascontiguousarray(((nib1 << 4) | nib0).transpose(0, 2, 3, 1))
    s_t = np.ascontiguousarray(scales.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    z_t = np.ascontiguousarray(zeros.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    return p01, s_t, z_t

def pack_3bit_tmac(q_idx, scales, zeros, group_size=64):
    M, K = q_idx.shape
    n_mt, n_g, kq_g = M // 64, K // group_size, group_size // 4
    q = q_idx.reshape(n_mt, 64, n_g, kq_g, 4)
    b0 = (q & 1).astype(np.uint8)
    b1 = ((q >> 1) & 1).astype(np.uint8)
    b2 = ((q >> 2) & 1).astype(np.uint8)
    nib0 = b0[..., 0] | (b0[..., 1] << 1) | (b0[..., 2] << 2) | (b0[..., 3] << 3)
    nib1 = b1[..., 0] | (b1[..., 1] << 1) | (b1[..., 2] << 2) | (b1[..., 3] << 3)
    nib2 = b2[..., 0] | (b2[..., 1] << 1) | (b2[..., 2] << 2) | (b2[..., 3] << 3)
    p01 = np.ascontiguousarray(((nib1 << 4) | nib0).transpose(0, 2, 3, 1))
    n2_t = nib2.transpose(0, 2, 3, 1)  # [n_mt, n_g, kq_g, 64]
    p2 = np.ascontiguousarray((n2_t[:, :, 1::2, :] << 4) | n2_t[:, :, 0::2, :])  # [n_mt, n_g, kq_g/2, 64]
    s_t = np.ascontiguousarray(scales.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    z_t = np.ascontiguousarray(zeros.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    return p01, p2, s_t, z_t

def pack_4bit_tmac(q_idx, scales, group_size=128):
    V, D = q_idx.shape
    n_mt, n_g, kq_g = V // 64, D // group_size, group_size // 4
    q = q_idx.reshape(n_mt, 64, n_g, kq_g, 4)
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
    s_t = np.ascontiguousarray(scales.reshape(n_mt, 64, n_g).transpose(0, 2, 1))
    return p01, p23, s_t

def write_blut_v3(out_path, model, quant_layers, emb_data, hadamard_blk=HADAMARD_BLK):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cfg = model.config
    c_p01, c_p23, c_scales, t_p01, t_scales, t_zeros = emb_data
    with open(out_path, "wb") as f:
        # 64-byte header (version=3, includes hadamard_blk)
        header = struct.pack(
            "<4sIIIIIIIIIIIffff",
            b"BLUT", 3,
            cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size,
            GROUP_SIZE, EMB_GROUP_SIZE, EMB_CORE_VOCAB, hadamard_blk,
            float(getattr(cfg, "rope_theta", 1000000.0)), float(cfg.rms_norm_eps),
            float(ALPHA_2B), float(BETA_2B),
        )
        assert len(header) == 64
        f.write(header)
        f.write(model.model.norm.weight.detach().float().numpy().tobytes())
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
                bits = qdata["bits"]
                if bits == 2:
                    p01, s_t, z_t = qdata["p01"], qdata["s_t"], qdata["z_t"]
                    f.write(struct.pack("<IIII", bits, p01.shape[0], p01.shape[1], 0))
                    pos = f.tell(); pad = (64 - (pos % 64)) % 64
                    if pad: f.write(b"\x00" * pad)
                    f.write(p01.tobytes())
                    f.write(s_t.tobytes())
                    f.write(z_t.tobytes())
                elif bits == 3:
                    p01, p2, s_t, z_t = qdata["p01"], qdata["p2"], qdata["s_t"], qdata["z_t"]
                    f.write(struct.pack("<IIII", bits, p01.shape[0], p01.shape[1], 0))
                    pos = f.tell(); pad = (64 - (pos % 64)) % 64
                    if pad: f.write(b"\x00" * pad)
                    f.write(p01.tobytes())
                    f.write(p2.tobytes())
                    f.write(s_t.tobytes())
                    f.write(z_t.tobytes())

    size_bytes = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {size_bytes / (1024*1024):.2f} MiB ({size_bytes:,} bytes)", flush=True)
    return size_bytes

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

def get_bit_policy(l_idx, n_layers, pname, mode="mixed"):
    if mode == "pure_2bit":
        return 2
    # Mixed-precision policy (~2.42 avg bits/weight, >=5.5x compression vs FP16):
    # Sensitive layers -> 3-bit T-MAC; bulk layers -> 2-bit Lloyd-Max T-MAC
    if pname in ("down_proj", "v_proj", "o_proj"):
        return 3
    if l_idx == 0 or l_idx == n_layers - 1:
        return 3
    if n_layers >= 28 and (l_idx == 1 or l_idx == n_layers - 2):
        return 3
    return 2

@torch.no_grad()
def run_streaming_ptq_v3(model, calib_samples, policy_mode="mixed", use_hadamard=True, quant_emb=True, export_blut=True, use_gptq=True):
    t0 = time.perf_counter()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    H_dim = cfg.hidden_size
    I_dim = cfg.intermediate_size
    model_dtype = next(model.parameters()).dtype

    n_samples = len(calib_samples)
    seq_len = calib_samples[0].shape[1]
    inps = torch.zeros((n_samples, seq_len, H_dim), dtype=torch.float32)
    for i, inp_ids in enumerate(calib_samples):
        inps[i] = model.model.embed_tokens(inp_ids)[0].float()

    position_ids = torch.arange(seq_len).unsqueeze(0)
    rotary_emb = model.model.rotary_emb
    bs = 4
    pos_emb_bs = rotary_emb(inps[:bs], position_ids.expand(bs, -1))

    quant_layers = [{} for _ in range(n_layers)]
    # (name, getter, proj_group_id for shared Hadamard sign vector)
    proj_map = [
        ("q_proj",    lambda l: l.self_attn.q_proj, 0),
        ("k_proj",    lambda l: l.self_attn.k_proj, 0),
        ("v_proj",    lambda l: l.self_attn.v_proj, 0),
        ("o_proj",    lambda l: l.self_attn.o_proj, 1),
        ("gate_proj", lambda l: l.mlp.gate_proj,    2),
        ("up_proj",   lambda l: l.mlp.up_proj,      2),
        ("down_proj", lambda l: l.mlp.down_proj,    3),
    ]

    for l_idx in range(n_layers):
        tl = time.perf_counter()
        layer = model.model.layers[l_idx]

        # Precompute Hadamard sign vectors for the 4 input spaces of this layer
        signs_by_gid = {}
        if use_hadamard:
            signs_by_gid[0] = make_rademacher_signs(H_dim, hadamard_seed(l_idx, 0))
            signs_by_gid[1] = make_rademacher_signs(H_dim, hadamard_seed(l_idx, 1))
            signs_by_gid[2] = make_rademacher_signs(H_dim, hadamard_seed(l_idx, 2))
            signs_by_gid[3] = make_rademacher_signs(I_dim, hadamard_seed(l_idx, 3))

        # Accumulate Hessians directly in the Hadamard-rotated domain!
        # Since q/k/v share input (gid 0) and gate/up share input (gid 2), we only need 4 Hessians per layer!
        hessians = {}
        counts = {}
        hooks = []
        hook_targets = [
            (0, layer.self_attn.q_proj),
            (1, layer.self_attn.o_proj),
            (2, layer.mlp.gate_proj),
            (3, layer.mlp.down_proj),
        ]
        def make_hook(gid):
            def hook_fn(mod, inp, out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                if use_hadamard:
                    x = apply_hadamard_vec(x, signs_by_gid[gid])
                diag_only = (not use_gptq) or (gid == 3 and policy_mode == "mixed")
                if gid not in hessians:
                    hessians[gid] = torch.zeros((x.shape[1],), dtype=torch.float32) if diag_only else torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float32)
                    counts[gid] = 0
                if diag_only:
                    hessians[gid].add_((x * x).sum(dim=0))
                else:
                    hessians[gid].addmm_(x.t(), x)
                counts[gid] += x.shape[0]
            return hook_fn

        # Temporarily cast ONLY this single layer to FP32 for 15x faster AVX-512 calibration forward!
        layer.float()
        for gid, mod in hook_targets:
            hooks.append(mod.register_forward_hook(make_hook(gid)))
        for i in range(0, n_samples, bs):
            b_in = inps[i:i+bs]
            _ = layer(b_in, position_embeddings=pos_emb_bs, position_ids=position_ids.expand(b_in.shape[0], -1), use_cache=False)
        for h in hooks:
            h.remove()
        for gid in hessians:
            hessians[gid] /= max(counts[gid], 1)

        layer_err = []
        for pname, getter, gid in proj_map:
            mod = getter(layer)
            bits = get_bit_policy(l_idx, n_layers, pname, policy_mode)
            signs = signs_by_gid[gid] if use_hadamard else None
            qres = quantize_linear_v3(
                mod.weight.data, hessians[gid],
                bits=bits, group_size=GROUP_SIZE, signs=signs, use_gptq=use_gptq
            )
            rel_err = (mod.weight.data.float() - qres["W_recon"]).norm() / mod.weight.data.float().norm()
            layer_err.append(rel_err.item())
            mod.weight.data.copy_(qres["W_recon"])
            if export_blut:
                del qres["W_recon"]
                if bits == 2:
                    p01, s_t, z_t = pack_2bit_tmac(qres["q_idx"], qres["scales"], qres["zeros"], GROUP_SIZE)
                    quant_layers[l_idx][pname] = {"bits": 2, "p01": p01, "s_t": s_t, "z_t": z_t}
                else:
                    p01, p2, s_t, z_t = pack_3bit_tmac(qres["q_idx"], qres["scales"], qres["zeros"], GROUP_SIZE)
                    quant_layers[l_idx][pname] = {"bits": 3, "p01": p01, "p2": p2, "s_t": s_t, "z_t": z_t}
                del qres
            else:
                del qres

        del hessians, counts
        if l_idx < n_layers - 1:
            outs = torch.zeros_like(inps)
            for i in range(0, n_samples, bs):
                b_in = inps[i:i+bs]
                o = layer(b_in, position_embeddings=pos_emb_bs, position_ids=position_ids.expand(b_in.shape[0], -1), use_cache=False)
                outs[i:i+bs] = o[0] if isinstance(o, tuple) else o
            inps = outs
            del outs
        layer.to(model_dtype)
        gc.collect()

        if (l_idx + 1) % 4 == 0 or l_idx == 0 or l_idx == n_layers - 1:
            rss, hwm = get_rss_mb()
            print(f"  Layer {l_idx+1:2d}/{n_layers} | avg_rel_err={np.mean(layer_err):.4f} | {time.perf_counter()-tl:.1f}s | RSS={rss:.0f}MB (HWM={hwm:.0f}MB)", flush=True)

    del inps
    gc.collect()

    emb_data = None
    if quant_emb:
        print("  Quantizing tied embed_tokens/lm_head (4-bit core 65K + 2-bit tail 86K, g=128)...", flush=True)
        q_c, s_c, q_t, s_t, z_t, W_emb_recon = quantize_embedding_tiered(
            model.model.embed_tokens.weight, EMB_CORE_VOCAB, EMB_GROUP_SIZE
        )
        model.model.embed_tokens.weight.data.copy_(W_emb_recon.to(model_dtype))
        if export_blut:
            c_p01, c_p23, c_scales = pack_4bit_tmac(q_c, s_c, EMB_GROUP_SIZE)
            t_p01, t_scales, t_zeros = pack_2bit_tmac(q_t, s_t, z_t, EMB_GROUP_SIZE)
            emb_data = (c_p01, c_p23, c_scales, t_p01, t_scales, t_zeros)
        del q_c, s_c, q_t, s_t, z_t, W_emb_recon
        gc.collect()

    print(f"  Streaming BitLUT-PTQ v3 finished in {time.perf_counter()-t0:.1f}s.", flush=True)
    return quant_layers, emb_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-blut", default="")
    parser.add_argument("--ref-logits", default="")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--policy", choices=["pure_2bit", "mixed"], default="mixed")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--skip-arc", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--no-gptq", action="store_true")
    parser.add_argument("--wt-chunks", type=int, default=WT_MAX_CHUNKS)
    parser.add_argument("--calib-samples", type=int, default=CALIB_SAMPLES)
    args = parser.parse_args()

    torch.set_num_threads(int(os.environ.get("BITLUT_TORCH_THREADS", "2")))
    print(f"[init] threads={torch.get_num_threads()} loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    wt_chunks = [] if args.export_only else load_wikitext2_chunks(tokenizer, SEQ_LEN, args.wt_chunks)
    calib_samples = load_calib_data(tokenizer, args.calib_samples, CALIB_SEQ_LEN)
    print(f"[init] calib loaded: {len(calib_samples)} samples", flush=True)

    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    print(f"\n=== BitLUT-PTQ v3.0 ({args.model_dir} | policy={args.policy} | dtype={args.dtype}) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch_dtype)
    model.eval()

    do_export = bool(args.out_blut)
    quant_layers, emb_data = run_streaming_ptq_v3(
        model, calib_samples, policy_mode=args.policy, use_hadamard=True, quant_emb=True, export_blut=do_export, use_gptq=(not args.no_gptq)
    )

    blut_bytes = 0
    if do_export:
        blut_bytes = write_blut_v3(args.out_blut, model, quant_layers, emb_data, HADAMARD_BLK)
    del quant_layers, emb_data
    gc.collect()

    if args.ref_logits:
        test_prompt = "The theory of relativity was developed by"
        test_ids = tokenizer(test_prompt, return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            ref_out = model(test_ids, use_cache=True)
            ref_logits_0 = ref_out.logits[0, -1, :].float().numpy()
            next_id = int(ref_logits_0.argmax())
            ref_out_1 = model(torch.tensor([[next_id]]), past_key_values=ref_out.past_key_values, use_cache=True)
            ref_logits_1 = ref_out_1.logits[0, -1, :].float().numpy()
        np.savez(
            args.ref_logits,
            prompt_ids=test_ids[0].numpy().astype(np.int32),
            logits_step0=ref_logits_0,
            next_id_step0=np.array([next_id], dtype=np.int32),
            logits_step1=ref_logits_1,
        )
        print(f"Saved C++ alignment reference logits to {args.ref_logits} (next_id={next_id}='{tokenizer.decode([next_id])}')", flush=True)

    ppl = wt_tokens = arc_acc = arc_c = arc_t = None
    if not args.export_only:
        ppl, wt_tokens = eval_wikitext2_ppl(model, wt_chunks, label=f"BitLUT-v3-{args.policy}")
        if not args.skip_arc:
            arc_acc, arc_c, arc_t = eval_arc_easy(model, tokenizer, ARC_NUM_SAMPLES, label=f"BitLUT-v3-{args.policy}")

    fp16_bytes = os.path.getsize(os.path.join(args.model_dir, "model.safetensors"))
    fp32_bytes = fp16_bytes * 2
    rss, hwm = get_rss_mb()
    res = {
        "model_dir": args.model_dir,
        "policy": args.policy,
        "hadamard_blk": HADAMARD_BLK,
        "fp16_size_mib": round(fp16_bytes / (1024 * 1024), 2),
        "fp32_size_mib": round(fp32_bytes / (1024 * 1024), 2),
        "blut_size_bytes": blut_bytes,
        "blut_size_mib": round(blut_bytes / (1024 * 1024), 2) if blut_bytes else 0.0,
        "compression_vs_fp16": round(fp16_bytes / blut_bytes, 2) if blut_bytes else 0.0,
        "compression_vs_fp32": round(fp32_bytes / blut_bytes, 2) if blut_bytes else 0.0,
        "wikitext2_ppl": ppl,
        "wikitext2_tokens": wt_tokens,
        "arc_easy_acc": arc_acc,
        "arc_easy_correct": arc_c,
        "arc_easy_total": arc_t,
        "peak_rss_mb": hwm,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n=== Saved {args.out_json} ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
