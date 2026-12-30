#!/usr/bin/env python3
"""Local interactive chat CLI for the BitLUT-Edge C++ engine (Qwen2.5 ChatML).

Pure Python standard library: uses the bundled `bitlut_tokenizer` module, so
no virtualenv or `tokenizers` package is required.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from bitlut_tokenizer import QwenTokenizer  # noqa: E402

DEFAULT_MODEL_DIR = os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct")
DEFAULT_BLUT = os.path.join(ROOT, "exports", "qwen2.5_1.5b_bitlut_v4.blut")
DEFAULT_CLI = os.path.join(ROOT, "bitlut_cli")
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def render_chat(messages):
    text = ""
    for m in messages:
        text += "<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"])
    text += "<|im_start|>assistant\n"
    return text


def encode_chat(tokenizer, messages):
    return tokenizer.encode(render_chat(messages), add_special_tokens=False).ids


def generate(cli, blut, prompt_ids, gen_tokens, rep_penalty, threads):
    cmd = [
        cli, "--model", blut, "--generate",
        "--threads", str(threads),
        "--gen-tokens", str(gen_tokens),
        "--rep-penalty", str(rep_penalty),
        "--prompt-ids", ",".join(str(i) for i in prompt_ids),
    ]
    env = dict(os.environ, OMP_WAIT_POLICY="ACTIVE", OMP_PROC_BIND="true")
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.time() - t0
    if out.returncode != 0:
        sys.stderr.write(out.stderr)
        raise RuntimeError("bitlut_cli failed with code %d" % out.returncode)
    lines = [l for l in out.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError("bitlut_cli produced no output: %s" % out.stdout[-400:])
    data = json.loads(lines[-1])
    return data["gen_ids"], elapsed, data.get("decode_tok_s", 0.0)


def run_once(args, tokenizer):
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.once})
    prompt_ids = encode_chat(tokenizer, messages)
    gen_ids, elapsed, tps = generate(args.cli, args.blut, prompt_ids, args.gen_tokens, args.rep_penalty, args.threads)
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print("[prompt_ids=%d, gen_tokens=%d, wall=%.2fs, decode=%.2f tok/s]" % (len(prompt_ids), len(gen_ids), elapsed, tps))
    print(reply)


def run_repl(args, tokenizer):
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    print("输入内容开始对话；/clear 清空历史，/exit 退出。")
    while True:
        try:
            user = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/clear":
            messages = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            print("已清空历史。")
            continue
        messages.append({"role": "user", "content": user})
        prompt_ids = encode_chat(tokenizer, messages)
        gen_ids, elapsed, tps = generate(args.cli, args.blut, prompt_ids, args.gen_tokens, args.rep_penalty, args.threads)
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
        print("\n模型> %s" % reply)
        print("[prompt_ids=%d, gen_tokens=%d, wall=%.2fs, decode=%.2f tok/s]" % (len(prompt_ids), len(gen_ids), elapsed, tps))
        messages.append({"role": "assistant", "content": reply})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="含 tokenizer.json 的目录")
    ap.add_argument("--tokenizer", default=None, help="直接指定 tokenizer.json 路径")
    ap.add_argument("--blut", default=DEFAULT_BLUT)
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--once", default=None, help="单轮模式：直接生成一条回复后退出")
    args = ap.parse_args()

    if not os.path.exists(args.blut):
        sys.exit("找不到权重文件: %s" % args.blut)
    if not (os.path.isfile(args.cli) and os.access(args.cli, os.X_OK)):
        sys.exit("找不到引擎可执行文件: %s（在项目目录运行 make）" % args.cli)
    tok_path = args.tokenizer or os.path.join(args.model_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        sys.exit("找不到分词器文件: %s" % tok_path)
    tokenizer = QwenTokenizer(tok_path)

    if args.once is not None:
        run_once(args, tokenizer)
    else:
        run_repl(args, tokenizer)


if __name__ == "__main__":
    main()
