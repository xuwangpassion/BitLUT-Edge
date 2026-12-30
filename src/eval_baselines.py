#!/usr/bin/env python3
"""
Phase 1: Real Baselines Evaluation for BitLUT-Edge
Measures:
  1. Model size (FP32 / BF16)
  2. WikiText-2 Perplexity (FP32 vs Naive RTN 2-bit, 32x512 = 16,384 real test tokens)
  3. ARC-Easy (250 real test questions, batched 0-shot length-normalized log-likelihood accuracy)
  4. PyTorch FP32 and PyTorch Dynamic INT8 speed (1T / 2T / 4T) & peak RSS
"""
import os
import gc
import time
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = os.environ.get("BITLUT_MODEL_DIR", "models/Qwen2.5-0.5B-Instruct")
WT_TEST_PATH = os.path.join(os.environ.get("BITLUT_DATA_DIR", "data"), "wikitext2/wikitext-2-raw-v1/test-00000-of-00001.parquet")
ARC_TEST_PATH = os.path.join(os.environ.get("BITLUT_DATA_DIR", "data"), "arc_easy/ARC-Easy/test-00000-of-00001.parquet")
RESULTS_PATH = "results/baselines.json"

SEQ_LEN = 512
WT_MAX_CHUNKS = 32       # 16,384 real WikiText-2 test tokens
ARC_NUM_SAMPLES = 250    # >= 200 real ARC-Easy test questions

def get_rss_mb():
    rss = hwm = 0.0
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    else:
        import resource
        maxrss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        rss = hwm = maxrss_mb
    return round(rss, 2), round(hwm, 2)

def load_wikitext2_chunks(tokenizer, seq_len=SEQ_LEN, max_chunks=WT_MAX_CHUNKS):
    df = pd.read_parquet(WT_TEST_PATH)
    text = "\n\n".join([t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 0])
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_chunks = min(len(enc) // seq_len, max_chunks)
    chunks = [enc[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_chunks)]
    return chunks

@torch.no_grad()
def eval_wikitext2_ppl(model, chunks, label="model", batch_size=2):
    t0 = time.perf_counter()
    nlls = []
    total_tokens = 0
    for i in range(0, len(chunks), batch_size):
        batch = torch.cat(chunks[i : i + batch_size], dim=0)
        out = model(batch, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        nlls.append(loss.item())
        total_tokens += targets.numel()
        done = min(i + batch_size, len(chunks))
        if done % 8 == 0 or done == len(chunks):
            cur_ppl = math.exp(sum(nlls) / total_tokens)
            print(f"  [{label}] WikiText-2 {done}/{len(chunks)} chunks | PPL={cur_ppl:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)
    ppl = math.exp(sum(nlls) / total_tokens)
    return round(ppl, 4), total_tokens

@torch.no_grad()
def eval_arc_easy(model, tokenizer, num_samples=ARC_NUM_SAMPLES, label="model", batch_size=16):
    df = pd.read_parquet(ARC_TEST_PATH).iloc[:num_samples]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # Build flat list of (q_idx, c_idx, full_ids, p_len)
    items = []
    gold_map = {}
    for q_idx, (_, row) in enumerate(df.iterrows()):
        q = row["question"]
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        gold_map[q_idx] = labels.index(ans_key)
        prompt = f"Question: {q}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        p_len = len(p_ids)
        for c_i, c_text in enumerate(texts):
            f_ids = tokenizer(prompt + " " + c_text, add_special_tokens=False).input_ids
            if len(f_ids) > p_len:
                items.append((q_idx, c_i, f_ids, p_len))

    # Sort by length for minimal padding waste
    items.sort(key=lambda x: len(x[2]))
    scores = {}
    t0 = time.perf_counter()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        max_len = max(len(x[2]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for bi, (_, _, f_ids, _) in enumerate(batch):
            L = len(f_ids)
            input_ids[bi, :L] = torch.tensor(f_ids, dtype=torch.long)
            attn_mask[bi, :L] = 1
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        for bi, (q_idx, c_i, f_ids, p_len) in enumerate(batch):
            L = len(f_ids)
            target = input_ids[bi, p_len:L]
            lp = log_probs[bi, p_len - 1 : L - 1, :]
            tok_lp = lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            scores.setdefault(q_idx, {})[c_i] = tok_lp.mean().item()
        done = min(start + batch_size, len(items))
        if done % 256 < batch_size or done == len(items):
            print(f"  [{label}] ARC-Easy choices {done}/{len(items)} | {time.perf_counter()-t0:.1f}s", flush=True)

    correct = 0
    total = 0
    for q_idx, gold_idx in gold_map.items():
        if q_idx not in scores:
            continue
        best_c = max(scores[q_idx].items(), key=lambda kv: kv[1])[0]
        if best_c == gold_idx:
            correct += 1
        total += 1
    acc = round(100.0 * correct / max(total, 1), 2)
    print(f"  [{label}] ARC-Easy Final: {correct}/{total} = {acc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    return acc, correct, total

@torch.no_grad()
def bench_pytorch_speed(model, tokenizer, threads_list=(1, 2, 4), prompt_len=64, gen_tokens=64, label="FP32"):
    prompt_text = "Explain how low-bit quantization and lookup table SIMD kernels accelerate large language model inference on edge CPUs. " * 4
    input_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids[:, :prompt_len]
    res = {}
    for n_t in threads_list:
        torch.set_num_threads(n_t)
        # Warmup
        out = model(input_ids[:, :16], use_cache=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _ = model(next_tok, past_key_values=pkv, use_cache=True)
        del out, pkv

        # Timed Prefill
        t0 = time.perf_counter()
        out = model(input_ids, use_cache=True)
        t_prefill = time.perf_counter() - t0
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Timed Decode
        t1 = time.perf_counter()
        for _ in range(gen_tokens):
            out = model(next_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        t_decode = time.perf_counter() - t1

        prefill_tps = prompt_len / t_prefill
        decode_tps = gen_tokens / t_decode
        ttft_ms = t_prefill * 1000.0
        rss, hwm = get_rss_mb()
        res[f"{n_t}T"] = {
            "prefill_tok_s": round(prefill_tps, 2),
            "decode_tok_s": round(decode_tps, 2),
            "ttft_ms": round(ttft_ms, 2),
            "rss_mb": rss,
            "hwm_mb": hwm,
        }
        print(f"  [{label} @ {n_t}T] Prefill={prefill_tps:.2f} tok/s (TTFT={ttft_ms:.1f}ms) | Decode={decode_tps:.2f} tok/s | RSS={rss:.0f}MB", flush=True)
        del out, pkv
    return res

def apply_naive_rtn_2bit_(model, group_size=64):
    """In-place naive symmetric uniform RTN 2-bit quantization on all transformer linear layers."""
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name:
                W = mod.weight.data.float()
                out_f, in_f = W.shape
                Wg = W.view(out_f, -1, group_size)
                max_abs = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = max_abs / 1.5
                q = torch.round(Wg / scale - 0.5).clamp(-2, 1) + 0.5
                Wq = (q * scale).view(out_f, in_f)
                mod.weight.data.copy_(Wq)

def save_results(results):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

def main():
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    chunks = load_wikitext2_chunks(tokenizer, SEQ_LEN, WT_MAX_CHUNKS)
    print(f"Loaded {len(chunks)} WikiText-2 chunks of {SEQ_LEN} tokens ({len(chunks)*SEQ_LEN} tokens).", flush=True)

    results = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "params": 494032768,
        "fp16_size_mb": round(os.path.getsize(os.path.join(MODEL_DIR, "model.safetensors")) / (1024 * 1024), 2),
        "fp32_size_mb": round(494032768 * 4 / (1024 * 1024), 2),
        "wikitext2_chunks": len(chunks),
        "wikitext2_seq_len": SEQ_LEN,
        "arc_easy_samples": ARC_NUM_SAMPLES,
    }

    # --- 1. PyTorch FP32 Baseline ---
    print("\n=== [1/3] PyTorch FP32 Baseline ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    fp32_speed = bench_pytorch_speed(model, tokenizer, threads_list=(1, 2, 4), label="PyTorch-FP32")
    torch.set_num_threads(2)
    fp32_ppl, wt_tokens = eval_wikitext2_ppl(model, chunks, label="FP32")
    fp32_arc_acc, fp32_arc_c, fp32_arc_t = eval_arc_easy(model, tokenizer, ARC_NUM_SAMPLES, label="FP32")
    results["fp32"] = {
        "wikitext2_ppl": fp32_ppl,
        "wikitext2_tokens": wt_tokens,
        "arc_easy_acc": fp32_arc_acc,
        "arc_easy_correct": fp32_arc_c,
        "arc_easy_total": fp32_arc_t,
        "speed": fp32_speed,
    }
    save_results(results)

    # --- 2. PyTorch Dynamic INT8 Speed Baseline ---
    print("\n=== [2/3] PyTorch Dynamic INT8 Speed ===", flush=True)
    q_model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    del model
    gc.collect()
    int8_speed = bench_pytorch_speed(q_model, tokenizer, threads_list=(1, 2, 4), label="PyTorch-INT8")
    results["pytorch_int8"] = {"speed": int8_speed}
    save_results(results)
    del q_model
    gc.collect()

    # --- 3. Naive RTN 2-bit Baseline ---
    print("\n=== [3/3] Naive RTN 2-bit (g=64) Baseline ===", flush=True)
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    apply_naive_rtn_2bit_(model, group_size=64)
    rtn_ppl, _ = eval_wikitext2_ppl(model, chunks, label="Naive-RTN-2bit")
    rtn_arc_acc, rtn_arc_c, rtn_arc_t = eval_arc_easy(model, tokenizer, ARC_NUM_SAMPLES, label="Naive-RTN-2bit")
    results["naive_rtn_2bit"] = {
        "group_size": 64,
        "wikitext2_ppl": rtn_ppl,
        "arc_easy_acc": rtn_arc_acc,
        "arc_easy_correct": rtn_arc_c,
        "arc_easy_total": rtn_arc_t,
    }
    save_results(results)
    del model
    gc.collect()
    print("\n=== Phase 1 Complete! ===", flush=True)

if __name__ == "__main__":
    main()
