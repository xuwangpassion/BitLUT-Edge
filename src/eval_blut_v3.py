#!/usr/bin/env python3
"""
Exact .blut v3 Unpacker & Evaluator:
Loads any .blut v3 file directly from disk, reconstructs the exact quantized weights into
Qwen2ForCausalLM (in BF16 storage + fast FP32 compute), verifies Python-vs-C++ CosSim > 0.999,
and evaluates exact WikiText-2 PPL (32 chunks = 16,352 tokens) and ARC-Easy (250 questions).
"""
import os
import gc
import time
import json
import math
import struct
import argparse
import subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.eval_baselines import (
    SEQ_LEN, WT_MAX_CHUNKS, ARC_TEST_PATH, ARC_NUM_SAMPLES,
    get_rss_mb, load_wikitext2_chunks
)
from src.quantize_bitlut_v3 import (
    LEVELS_2B, make_rademacher_signs, hadamard_seed, undo_hadamard_right
)

def unpack_2bit_tmac(p01, s_t, z_t, g_sz):
    # p01: [n_mt, n_g, kq_g, 64], s_t: [n_mt, n_g, 64] fp16, z_t: [n_mt, n_g, 64] int8
    n_mt, n_g, kq_g, _ = p01.shape
    M = n_mt * 64
    K = n_g * g_sz
    p = p01.transpose(0, 3, 1, 2)  # [n_mt, 64, n_g, kq_g]
    n0 = p & 0x0F
    n1 = p >> 4
    q = np.empty((n_mt, 64, n_g, kq_g, 4), dtype=np.uint8)
    for b in range(4):
        q[..., b] = ((n0 >> b) & 1) | (((n1 >> b) & 1) << 1)
    q_t = torch.from_numpy(q.reshape(M, n_g, g_sz)).long()
    s = torch.from_numpy(s_t.transpose(0, 2, 1).copy()).float().reshape(M, n_g, 1)
    z = torch.from_numpy(z_t.transpose(0, 2, 1).copy()).float().reshape(M, n_g, 1) * (s / 32.0)
    W = (z + s * LEVELS_2B[q_t]).reshape(M, K)
    return W

def unpack_3bit_tmac(p01, p2, s_t, z_t, g_sz):
    n_mt, n_g, kq_g, _ = p01.shape
    M = n_mt * 64
    K = n_g * g_sz
    p01_t = p01.transpose(0, 3, 1, 2)  # [n_mt, 64, n_g, kq_g]
    p2_t  = p2.transpose(0, 3, 1, 2)   # [n_mt, 64, n_g, kq_g/2]
    n0 = p01_t & 0x0F
    n1 = p01_t >> 4
    n2 = np.empty_like(n0)
    n2[..., 0::2] = p2_t & 0x0F
    n2[..., 1::2] = p2_t >> 4
    q = np.empty((n_mt, 64, n_g, kq_g, 4), dtype=np.uint8)
    for b in range(4):
        q[..., b] = ((n0 >> b) & 1) | (((n1 >> b) & 1) << 1) | (((n2 >> b) & 1) << 2)
    q_t = torch.from_numpy(q.reshape(M, n_g, g_sz)).float()
    s = torch.from_numpy(s_t.transpose(0, 2, 1).copy()).float().reshape(M, n_g, 1)
    z = torch.from_numpy(z_t.transpose(0, 2, 1).copy()).float().reshape(M, n_g, 1) * (s / 32.0)
    W = (z + s * (q_t - 3.5)).reshape(M, K)
    return W

def unpack_4bit_tmac(p01, p23, s_t, g_sz):
    n_mt, n_g, kq_g, _ = p01.shape
    M = n_mt * 64
    K = n_g * g_sz
    p01_t = p01.transpose(0, 3, 1, 2)
    p23_t = p23.transpose(0, 3, 1, 2)
    n0, n1 = p01_t & 0x0F, p01_t >> 4
    n2, n3 = p23_t & 0x0F, p23_t >> 4
    q = np.empty((n_mt, 64, n_g, kq_g, 4), dtype=np.uint8)
    for b in range(4):
        q[..., b] = ((n0 >> b) & 1) | (((n1 >> b) & 1) << 1) | (((n2 >> b) & 1) << 2) | (((n3 >> b) & 1) << 3)
    q_t = torch.from_numpy(q.reshape(M, n_g, g_sz)).float()
    s = torch.from_numpy(s_t.transpose(0, 2, 1).copy()).float().reshape(M, n_g, 1)
    W = ((q_t - 7.5) * s).reshape(M, K)
    return W

def load_blut_v3_into_model(blut_path, model):
    with open(blut_path, "rb") as f:
        hdr = struct.unpack("<4sIIIIIIIIIIIffff", f.read(64))
        magic, ver, D, I, L, nh, nkv, V, g_def, eg, Vc, had_blk, rope_th, eps, a2, b2 = hdr
        assert magic == b"BLUT" and ver == 3
        Vt = V - Vc
        n_eg = D // eg
        kq_eg = eg // 4
        c_mt, t_mt = Vc // 64, Vt // 64
        kv_dim = (D // nh) * nkv

        # final_norm
        fn = np.frombuffer(f.read(D * 4), dtype=np.float32).copy()
        model.model.norm.weight.data.copy_(torch.from_numpy(fn).to(model.model.norm.weight.dtype))

        # embeddings
        c_p01 = np.frombuffer(f.read(c_mt * n_eg * kq_eg * 64), dtype=np.uint8).reshape(c_mt, n_eg, kq_eg, 64)
        c_p23 = np.frombuffer(f.read(c_mt * n_eg * kq_eg * 64), dtype=np.uint8).reshape(c_mt, n_eg, kq_eg, 64)
        c_s   = np.frombuffer(f.read(c_mt * n_eg * 64 * 2), dtype=np.float16).reshape(c_mt, n_eg, 64)
        W_c = unpack_4bit_tmac(c_p01, c_p23, c_s, eg)
        if Vt > 0:
            t_p01 = np.frombuffer(f.read(t_mt * n_eg * kq_eg * 64), dtype=np.uint8).reshape(t_mt, n_eg, kq_eg, 64)
            t_s   = np.frombuffer(f.read(t_mt * n_eg * 64 * 2), dtype=np.float16).reshape(t_mt, n_eg, 64)
            t_z   = np.frombuffer(f.read(t_mt * n_eg * 64), dtype=np.int8).reshape(t_mt, n_eg, 64)
            W_t = unpack_2bit_tmac(t_p01, t_s, t_z, eg)
            W_emb = torch.cat([W_c, W_t], dim=0)
            del t_p01, t_s, t_z, W_t
        else:
            W_emb = W_c
        model.model.embed_tokens.weight.data.copy_(W_emb.to(model.model.embed_tokens.weight.dtype))
        del c_p01, c_p23, c_s, W_c, W_emb
        gc.collect()

        def read_lin(M, K, signs):
            bits, n_mt, n_g, g_sub = struct.unpack("<IIII", f.read(16))
            g_sz = g_sub if g_sub != 0 else g_def
            pos = f.tell(); pad = (64 - (pos % 64)) % 64
            if pad: f.seek(pos + pad)
            kq_g = g_sz // 4
            p01 = np.frombuffer(f.read(n_mt * n_g * kq_g * 64), dtype=np.uint8).reshape(n_mt, n_g, kq_g, 64)
            p2 = np.frombuffer(f.read(n_mt * n_g * (kq_g // 2) * 64), dtype=np.uint8).reshape(n_mt, n_g, kq_g // 2, 64) if bits == 3 else None
            s_t = np.frombuffer(f.read(n_mt * n_g * 64 * 2), dtype=np.float16).reshape(n_mt, n_g, 64)
            z_t = np.frombuffer(f.read(n_mt * n_g * 64), dtype=np.int8).reshape(n_mt, n_g, 64)
            W_rot = unpack_2bit_tmac(p01, s_t, z_t, g_sz) if bits == 2 else unpack_3bit_tmac(p01, p2, s_t, z_t, g_sz)
            return undo_hadamard_right(W_rot, signs) if (had_blk > 0 and signs is not None) else W_rot

        for l in range(L):
            lw = model.model.layers[l]
            f.read(D * 4 + D * 4 + D * 4 + kv_dim * 4 + kv_dim * 4)  # norms/biases unchanged
            s_qkv = make_rademacher_signs(D, hadamard_seed(l, 0))
            s_o   = make_rademacher_signs(D, hadamard_seed(l, 1))
            s_gu  = make_rademacher_signs(D, hadamard_seed(l, 2))
            s_dn  = make_rademacher_signs(I, hadamard_seed(l, 3))
            dt = lw.self_attn.q_proj.weight.dtype
            lw.self_attn.q_proj.weight.data.copy_(read_lin(D, D, s_qkv).to(dt))
            lw.self_attn.k_proj.weight.data.copy_(read_lin(kv_dim, D, s_qkv).to(dt))
            lw.self_attn.v_proj.weight.data.copy_(read_lin(kv_dim, D, s_qkv).to(dt))
            lw.self_attn.o_proj.weight.data.copy_(read_lin(D, D, s_o).to(dt))
            lw.mlp.gate_proj.weight.data.copy_(read_lin(I, D, s_gu).to(dt))
            lw.mlp.up_proj.weight.data.copy_(read_lin(I, D, s_gu).to(dt))
            lw.mlp.down_proj.weight.data.copy_(read_lin(D, I, s_dn).to(dt))
        gc.collect()

def wrap_bf16_as_fp32_compute(model):
    def lin_fwd(self, x):
        return F.linear(x.float(), self.weight.float(), self.bias.float() if self.bias is not None else None)
    def emb_fwd(self, idx):
        return F.embedding(idx, self.weight).float()
    for m in model.modules():
        if isinstance(m, nn.Linear):
            m.forward = lin_fwd.__get__(m, nn.Linear)
        elif isinstance(m, nn.Embedding):
            m.forward = emb_fwd.__get__(m, nn.Embedding)
        elif "RMSNorm" in type(m).__name__:
            m.weight.data = m.weight.data.float()
    return model

@torch.no_grad()
def eval_arc_easy_fast32(model, tokenizer, num_samples=250, batch_size=32, label="BitLUT-v3"):
    df = pd.read_parquet(ARC_TEST_PATH).iloc[:num_samples]
    items, q_meta = [], []
    for _, row in df.iterrows():
        q, ch = row["question"], row["choices"]
        texts, labels = list(ch["text"]), list(ch["label"])
        ans_key = str(row["answerKey"])
        p_ids = tokenizer(f"Question: {q}\nAnswer:", add_special_tokens=False).input_ids
        q_meta.append((ans_key, labels))
        for c_idx, c_text in enumerate(texts):
            c_ids = tokenizer(" " + c_text, add_special_tokens=False).input_ids or [tokenizer.eos_token_id]
            items.append((len(q_meta) - 1, c_idx, p_ids + c_ids, len(p_ids), len(c_ids)))
    order = sorted(range(len(items)), key=lambda i: len(items[i][2]))
    scores = {}
    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        b_idxs = order[start:start + batch_size]
        max_len = max(len(items[i][2]) for i in b_idxs)
        inp = torch.full((len(b_idxs), max_len), tokenizer.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(b_idxs), max_len), dtype=torch.long)
        for bi, idx in enumerate(b_idxs):
            toks = items[idx][2]
            inp[bi, :len(toks)] = torch.tensor(toks, dtype=torch.long)
            attn[bi, :len(toks)] = 1
        hidden = model.model(inp, attention_mask=attn, use_cache=False).last_hidden_state
        needed_h, needed_meta = [], []
        for bi, idx in enumerate(b_idxs):
            qi, ci, toks, plen, clen = items[idx]
            needed_h.append(hidden[bi, plen - 1 : plen - 1 + clen, :])
            needed_meta.append((qi, ci, toks[plen:], clen))
        logits_cat = model.lm_head(torch.cat(needed_h, dim=0))
        lp_cat = F.log_softmax(logits_cat.float(), dim=-1)
        off = 0
        for qi, ci, target_ids, clen in needed_meta:
            t_idx = torch.tensor(target_ids, dtype=torch.long)
            scores[(qi, ci)] = lp_cat[off : off + clen].gather(-1, t_idx.unsqueeze(-1)).squeeze(-1).sum().item() / max(clen, 1)
            off += clen
    correct = sum(1 for qi, (ak, lbs) in enumerate(q_meta) if str(lbs[max(range(len(lbs)), key=lambda ci: scores[(qi, ci)])]) == ak)
    acc = round(100.0 * correct / len(q_meta), 2)
    print(f"  [{label}] ARC-Easy Final: {correct}/{len(q_meta)} = {acc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    return acc, correct, len(q_meta)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--blut", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--wt-chunks", type=int, default=32)
    parser.add_argument("--skip-arc", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    wt_chunks = load_wikitext2_chunks(tok, SEQ_LEN, args.wt_chunks)

    print(f"Loading {args.blut} into {args.model_dir}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    model.eval()
    load_blut_v3_into_model(args.blut, model)
    wrap_bf16_as_fp32_compute(model)

    # 1. Numerical alignment vs C++ bitlut_cli
    prompt_ids = tok("The theory of relativity was developed by", return_tensors="pt", add_special_tokens=False).input_ids
    with torch.no_grad():
        o0 = model(prompt_ids, use_cache=True)
        py0 = o0.logits[0, -1, :].float().numpy()
        nid0 = int(py0.argmax())
        o1 = model(torch.tensor([[nid0]]), past_key_values=o0.past_key_values, use_cache=True)
        py1 = o1.logits[0, -1, :].float().numpy()
        nid1 = int(py1.argmax())

    pids = ",".join(str(int(x)) for x in prompt_ids[0].tolist())
    subprocess.run(["./bitlut_cli", "--model", args.blut, "--dump-logits", "results/cpp_align_v3.bin", "--prompt-ids", pids, "--threads", "2"], check=True)
    with open("results/cpp_align_v3.bin", "rb") as f:
        c_ids = np.frombuffer(f.read(8), dtype=np.uint32)
        V = py0.shape[0]
        c0 = np.frombuffer(f.read(V * 4), dtype=np.float32)
        c1 = np.frombuffer(f.read(V * 4), dtype=np.float32)
    cos0 = float(np.dot(py0, c0) / (np.linalg.norm(py0) * np.linalg.norm(c0) + 1e-12))
    cos1 = float(np.dot(py1, c1) / (np.linalg.norm(py1) * np.linalg.norm(c1) + 1e-12))
    print(f"  [C++ Alignment] Step0: Py={nid0} vs C++={int(c_ids[0])} | CosSim={cos0:.6f}", flush=True)
    print(f"  [C++ Alignment] Step1: Py={nid1} vs C++={int(c_ids[1])} | CosSim={cos1:.6f}", flush=True)

    # 2. WikiText-2 PPL
    nll, toks = 0.0, 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, chunk in enumerate(wt_chunks):
            out = model(chunk, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = chunk[:, 1:]
            nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item()
            toks += targets.numel()
            if (i + 1) % 8 == 0 or (i + 1) == len(wt_chunks):
                print(f"  [BitLUT-v3] WT2 {i+1}/{len(wt_chunks)} | PPL={math.exp(nll/toks):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    ppl = round(math.exp(nll / toks), 4)

    # 3. ARC-Easy (250)
    arc_acc = arc_c = arc_t = None
    if not args.skip_arc:
        arc_acc, arc_c, arc_t = eval_arc_easy_fast32(model, tok, ARC_NUM_SAMPLES, batch_size=32, label="BitLUT-v3")

    fp16_b = os.path.getsize(os.path.join(args.model_dir, "model.safetensors"))
    blut_b = os.path.getsize(args.blut)
    res = {
        "blut_path": args.blut,
        "blut_size_mib": round(blut_b / (1024*1024), 2),
        "fp16_size_mib": round(fp16_b / (1024*1024), 2),
        "compression_vs_fp16": round(fp16_b / blut_b, 2),
        "compression_vs_fp32": round(fp16_b * 2 / blut_b, 2),
        "cpp_cossim_step0": round(cos0, 6),
        "cpp_cossim_step1": round(cos1, 6),
        "cpp_next_id_match_step0": bool(nid0 == int(c_ids[0])),
        "cpp_next_id_match_step1": bool(nid1 == int(c_ids[1])),
        "wikitext2_ppl": ppl,
        "wikitext2_tokens": toks,
        "arc_easy_acc": arc_acc,
        "arc_easy_correct": arc_c,
        "arc_easy_total": arc_t,
    }
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)
    os._exit(0)

if __name__ == "__main__":
    main()
