#!/usr/bin/env python3
"""BitLUT-Edge v4.1 local chat server (pure Python standard library).

Serves the bundled web UI and bridges it to the native `bitlut_cli` engine:

  GET  /              -> app/index.html
  GET  /api/models    -> engine + 0.5B / 1.5B model availability
  GET  /api/health    -> liveness probe / single-instance marker ("app": "bitlut")
  POST /api/chat      -> SSE stream: {"type": "pre"|"token"|"done"|"error", ...}
  POST /api/stop      -> stop the running generation (also stops prefill)
  POST /api/setup     -> scan Downloads/Desktop and merge split weight zips
  POST /api/shutdown  -> stop engine and exit the server cleanly

No third-party Python packages are required: tokenization is handled by the
bundled `bitlut_tokenizer` module and HTTP by `http.server`.
"""
import argparse
import errno
import json
import os
import platform
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from bitlut_tokenizer import QwenTokenizer  # noqa: E402
import mem_os  # noqa: E402
import setup_weights  # noqa: E402

APP_ID = "bitlut"
VERSION = "4.1"
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1k9dFW-7fn11FkI9xsTsphkAo9xC1OO6B"
EOS_IDS = (151645, 151643)

# Prompt budget (tokens) before generation:
#   auto   -> scales down as max_new_tokens grows, capped for CPU prefill speed
#   manual -> max_context - max_new_tokens (release behaviour, up to 4096)
AUTO_PROMPT_BASE = 512
AUTO_PROMPT_MAX = 384
MIN_PROMPT_BUDGET = 128

MODEL_CANDIDATES = {
    "0.5b": [
        "qwen2.5_0.5b_bitlut_v3.blut",
        "qwen2.5_0.5b.blut",
    ],
    "1.5b": [
        "qwen2.5_1.5b_bitlut_v4.blut",
        "qwen2.5_1.5b_bitlut_v3.blut",
        "qwen2.5_1.5b.blut",
    ],
}

STATE = {
    "cli": None,
    "html": None,
    "tokenizer": None,
    "models_dirs": [],
    "install_dir": None,
    "setup_search_dirs": [],
    "data_dir": None,
    "mem": None,
    "default_threads": 4,
}

GEN_LOCK = threading.Lock()
SETUP_LOCK = threading.Lock()
CURRENT_LOCK = threading.Lock()
CURRENT = {"proc": None, "stop": False}

# ---------------------------------------------------------------------------
# Friends Circle / Mem-OS constants (mirrors BitLUT-Chat v2.1 semantics)
# ---------------------------------------------------------------------------
MAX_FRIEND_SESSIONS = 8
FRIEND_LOCK = threading.RLock()
FRIEND_STATE = {"sessions": {}, "clock": 0}

EMOTIONAL_KWS = (
    "累", "崩溃", "难过", "烦", "痛", "哭", "加班", "熬夜", "散架", "发烧", "生病",
    "生气", "委屈", "焦虑", "压力", "失眠", "睡不着", "紧张", "胃", "不舒服", "头疼",
    "答辩", "活过来了", "结束了", "撑不住", "受不了",
)
QUESTION_KWS = (
    "?", "？", "吗", "呢", "么", "啥", "什么", "怎么", "哪", "几点", "谁",
    "为什么", "要不要", "行不行", "可不可以", "在干嘛", "干嘛", "在吗",
)
LOW_INFO_SET = {
    "嗯", "嗯嗯", "嗯嗯嗯", "嗯呐", "嗯哼", "好", "好的", "好滴", "好哒", "好呀", "好嘞",
    "行", "行的", "行吧", "可以", "ok", "okay", "okk", "kk", "k",
    "哈哈", "哈哈哈", "哈哈哈哈", "哈哈哈哈哈", "呵呵", "嘿嘿", "嘻嘻",
    "哦", "哦哦", "噢", "噢噢", "收到", "知道了", "明白", "了解",
    "没事", "没关系", "不客气", "谢谢", "谢啦", "谢了", "多谢",
    "晚安", "安", "安安", "拜拜", "白白", "88", "886", "先睡了", "去忙了", "回聊", "回头见",
    "先忙了", "先走了", "去睡了", "睡了", "下次聊", "改天聊", "好嘞", "好好", "好好好",
    "行行", "行行行", "嗯呢", "好滴", "好吧", "得了", "先这样", "就这样", "OK啦",
}

FRIEND_DIRECT_SYS = (
    "你在微信上以真实好友身份直接回复用户。严格遵守：只回一句10到25字的口语短句，"
    "自然融入你的职业视角和性格，不自我介绍，不要客服腔，不要说教，不要列序号，不要句号结尾。"
    "如果用户只是敷衍结束语，只输出[SILENCE]。\n"
)
FRIEND_DIRECT_SHOTS = (
    ("在干嘛", "刚忙完歇会儿，你呢"),
    ("嗯嗯行，先忙了", "[SILENCE]"),
)
FRIEND_COPILOT_SYS = (
    "你是微信聊天辅助助手，帮用户写一句10到25字的口语短句回复。自然结合记忆卡片里的共同经历，"
    "不要客服腔，不要列序号，不要句号结尾。\n"
)
FRIEND_COPILOT_STYLES = (
    (
        "克制简短",
        "回复风格：克制简短、直接回应。\n",
        (("今天好累啊，不想动了", "那就早点睡"), ("周末出来吃饭不", "行，你定地方")),
    ),
    (
        "温柔共情",
        "回复风格：温柔共情、先接住对方情绪，语气软一点。\n",
        (("今天好累啊，不想动了", "辛苦啦，先歇会儿，别硬撑"), ("周末出来吃饭不", "好呀，正好想见你了")),
    ),
    (
        "轻松接梗",
        "回复风格：轻松幽默、带点调侃接梗。\n",
        (("今天好累啊，不想动了", "哈哈，快躺平充会儿电"), ("周末出来吃饭不", "走起，你请客我买单")),
    ),
)
FRIEND_PROMPT_BUDGET = 420

_FALLBACK_DIRECT = {
    "doing": {
        "laochen": "改bug呢，别催",
        "linxia": "改稿呢，快瞎了",
        "zhouyisheng": "刚下夜班，准备补觉",
        "aze": "盯盘呢，晚点聊",
        "xiaoman": "店里摸鱼呢，来喝咖啡",
    },
    "tired": {
        "laochen": "别硬撑，先歇会儿再说",
        "linxia": "抱抱，先摆烂一会儿也没事",
        "zhouyisheng": "先停一停，睡够再说",
        "aze": "先别想那么多，睡一觉",
        "xiaoman": "辛苦啦，先喝口热的缓缓",
    },
    "good": {
        "laochen": "可以啊，总算干了件人事",
        "linxia": "哇，恭喜！必须庆祝",
        "zhouyisheng": "不错，记得别太拼",
        "aze": "漂亮，这波稳",
        "xiaoman": "太棒啦，替你开心",
    },
    "work": {
        "laochen": "改完记得跑回归，别又炸了",
        "linxia": "甲方又改了？先别急着崩溃",
        "zhouyisheng": "忙完记得吃饭，别硬熬",
        "aze": "先看逻辑，别拍脑袋",
        "xiaoman": "慢慢来，先喝口水再弄",
    },
}
_FALLBACK_COPILOT = {
    "克制简短": {
        "health": "先注意身体，别拖",
        "tired": "先歇会儿，别硬撑",
        "invite": "行，你定地方",
        "good": "可以，恭喜",
        "doing": "刚忙完，你呢",
        "work": "稳住，问题不大",
        "thanks": "小事",
        "default": "行，听你的",
    },
    "温柔共情": {
        "health": "先照顾好自己，别硬扛",
        "tired": "辛苦啦，先歇会儿，别硬撑",
        "invite": "好呀，正好想见你了",
        "good": "太棒了，真替你开心",
        "doing": "刚忙完，你呢",
        "work": "慢慢来，别太为难自己",
        "thanks": "跟我还客气啥呀",
        "default": "嗯嗯，我在听呢",
    },
    "轻松接梗": {
        "health": "身体都报警了，赶紧躺平",
        "tired": "快躺平充会儿电，别卷了",
        "invite": "走起，你请客我买单",
        "good": "可以啊，这波必须请客",
        "doing": "摸鱼呢，差点被抓包",
        "work": "又改需求？产品经理欠收拾",
        "thanks": "客气啥，下次请我喝奶茶",
        "default": "哈哈，不愧是你",
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_model(key):
    for d in STATE["models_dirs"]:
        for name in MODEL_CANDIDATES.get(key, []):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    return None


def cli_ready():
    cli = STATE["cli"]
    return bool(cli and os.path.isfile(cli) and os.access(cli, os.X_OK))


def model_info(key):
    path = find_model(key)
    if not path:
        return {"available": False, "path": None, "size_mb": 0}
    try:
        size_mb = round(os.path.getsize(path) / (1024.0 * 1024.0), 1)
    except OSError:
        size_mb = 0
    return {"available": True, "path": os.path.basename(path), "size_mb": size_mb}


def get_status_payload():
    return {
        "cli_ready": cli_ready(),
        "platform": platform.system(),
        "drive_folder_url": DRIVE_FOLDER_URL,
        "models": {key: model_info(key) for key in MODEL_CANDIDATES},
    }


def render_chat(messages):
    parts = []
    for m in messages:
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]))
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def normalize_messages(raw):
    msgs = []
    for m in raw if isinstance(raw, list) else []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            continue
        if not isinstance(content, str) or not content.strip():
            continue
        msgs.append({"role": role, "content": content})
    if not msgs:
        raise ValueError("消息为空")
    if msgs[0]["role"] == "system":
        msgs = [msgs[0]] + [m for m in msgs[1:] if m["role"] != "system"]
    else:
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
    if len(msgs) < 2:
        raise ValueError("缺少用户消息")
    if msgs[-1]["role"] != "user":
        raise ValueError("最后一条消息必须来自用户")
    return msgs


def prompt_budget(context_mode, max_context, max_new_tokens):
    if context_mode == "auto":
        return max(MIN_PROMPT_BUDGET, min(AUTO_PROMPT_MAX, AUTO_PROMPT_BASE - max_new_tokens))
    return max(MIN_PROMPT_BUDGET, max_context - max_new_tokens)


def build_prompt_ids(tok, msgs, budget):
    """Render the ChatML prompt, dropping oldest turns until it fits `budget` tokens."""
    work = list(msgs)
    dropped = 0
    while True:
        ids = tok.encode(render_chat(work), add_special_tokens=False).ids
        if len(ids) <= budget:
            return ids, dropped
        first = 1 if work[0]["role"] == "system" else 0
        if first >= len(work) - 1:
            # Only the system prompt and the newest message remain: keep the tail.
            return ids[-budget:], dropped
        work.pop(first)
        dropped += 1
        if first < len(work) - 1 and work[first]["role"] == "assistant":
            work.pop(first)
            dropped += 1


def engine_env():
    env = dict(os.environ)
    env["OMP_WAIT_POLICY"] = "ACTIVE"
    env["OMP_PROC_BIND"] = "true"
    return env


def kill_proc(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()
    except Exception:
        pass


def current_proc():
    with CURRENT_LOCK:
        return CURRENT.get("proc")


def request_stop():
    with CURRENT_LOCK:
        CURRENT["stop"] = True
        proc = CURRENT.get("proc")
    return proc


# ---------------------------------------------------------------------------
# Friends Circle helpers (rule gate, prompt builder, reply cleaning, fallback)
# ---------------------------------------------------------------------------
def default_data_dir():
    env = os.environ.get("BITLUT_DATA_DIR", "").strip()
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if platform.system() == "Darwin":
        return os.path.expanduser("~/Library/Application Support/BitLUT-Edge")
    return os.path.expanduser("~/.bitlut-edge")


def _fmt_num(x, nd=3):
    s = ("%." + str(nd) + "f") % float(x)
    return s.rstrip("0").rstrip(".") or "0"


def _strip_punct_and_lower(s):
    t = s or ""
    for p in (" ", "\t", "\r", "\n", "。", "，", "！", "!", "~", "～", ".", ",", "、", "…", "—", "-"):
        t = t.replace(p, "")
    return t.lower()


def _coalesce_messages(msgs):
    out = ""
    for raw in msgs or []:
        t = (raw or "").strip()
        if not t:
            continue
        if out:
            has_punct = out.endswith(("，", "。", "！", "？", "!", "?", ",", "."))
            out += (" " if has_punct else "，") + t
        else:
            out = t
    return out


def _evaluate_rule_gate(raw_msgs, coalesced):
    """0 ms rule fast-path silence gating (same keyword sets as BitLUT-Chat v2.1)."""
    if not coalesced:
        return False, "empty_message", "无有效消息，建议不回"
    if any(k in coalesced for k in EMOTIONAL_KWS):
        return True, "emotional_need", ""
    if any(k in coalesced for k in QUESTION_KWS):
        return True, "question_or_engagement", ""
    non_empty = 0
    all_low = True
    for m in raw_msgs or []:
        norm = _strip_punct_and_lower(m)
        if not norm:
            continue
        non_empty += 1
        if norm not in LOW_INFO_SET:
            all_low = False
            break
    if non_empty > 0 and all_low:
        return False, "low_info_ack", "建议不回或仅回一个表情"
    if _strip_punct_and_lower(coalesced) in LOW_INFO_SET:
        return False, "low_info_ack", "建议不回或仅回一个表情"
    # Multi-part acknowledgements sent on one line, e.g. "嗯嗯，好的" / "行，先忙了"
    parts = [p for p in re.split(r"[，,、。！!？?\s~～]+", coalesced) if p.strip()]
    if parts and all(_strip_punct_and_lower(p) in LOW_INFO_SET for p in parts):
        return False, "low_info_ack", "建议不回或仅回一个表情"
    return True, "normal_chat", ""


_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE00-\uFE0F\u200D\u20E3]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _char_allowed(ch):
    o = ord(ch)
    if 0x20 <= o <= 0x7E:
        return True
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
        return True
    if 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return True
    if 0x2010 <= o <= 0x2027 or 0x2030 <= o <= 0x205E:
        return True
    return o == 0x00B7


def _has_weird_chars(s):
    return any(not _char_allowed(c) for c in (s or ""))


def _is_model_silence_raw(raw):
    u = (raw or "").upper()
    if "[SILENCE]" in u or "[SKIP]" in u or "[CLOSED]" in u:
        return True
    st = u.lstrip()
    return st.startswith("SILENCE") or st.startswith("SKIP")


def _clean_reply_text(raw):
    s = raw or ""
    s = s.replace("\ufffd", "")
    s = _CTRL_RE.sub("", s)
    s = _EMOJI_RE.sub("", s)
    s = s.strip()
    nl = s.find("\n")
    if nl != -1:
        s = s[:nl].strip()
    for mk in ("```", "**", "##", "<|", "[好友档案", "[记忆卡片", "[记忆"):
        i = s.find(mk)
        if i > 0:
            s = s[:i].strip()
    lb = s.find("[")
    if lb >= 2:
        s = s[:lb].strip()
    s = re.sub(r"[（(][^（）()]{1,8}[）)]\s*$", "", s).strip()
    for a, b in (('"', '"'), ("“", "”"), ("「", "」"), ("『", "』"), ("'", "'")):
        if len(s) >= 2 and s.startswith(a) and s.endswith(b):
            s = s[1:-1].strip()
    s = re.sub(r"^\d+[\.、\)]\s*", "", s)
    s = re.sub(r"^[-•·]\s*", "", s)
    for m in re.finditer(r"[。！？!?]", s):
        if m.start() >= 4:
            s = s[:m.start()]
            break
    s = re.sub(r"[ \t\u3000]+", " ", s).strip()
    s = s.strip("\"'“”「」『』。，,；;、…~～ ")
    if len(s) > 36:
        head = s[:35]
        cut = max(head.rfind("，"), head.rfind("、"), head.rfind(" "))
        if cut >= 8:
            head = head[:cut]
        s = head.rstrip("，,、 ")
    return s


def _looks_degenerate(text):
    """Detect repetitive / rambling output (common with the 2-bit 0.5B model)."""
    cjk = "".join(c for c in (text or "") if "\u4e00" <= c <= "\u9fff")
    n = len(cjk)
    if n < 6:
        return False
    for size in (4, 3, 2):
        counts = {}
        for i in range(n - size + 1):
            g = cjk[i:i + size]
            counts[g] = counts.get(g, 0) + 1
        limit = {4: 2, 3: 3, 2: 4}[size]
        if counts and max(counts.values()) >= limit:
            return True
    if n >= 16 and len(set(cjk)) <= max(6, int(n * 0.45)):
        return True
    return False


def _reply_quality_ok(text):
    if not text or len(text) < 2 or len(text) > 38:
        return False
    if _looks_degenerate(text):
        return False
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if cjk < 2:
        return False
    if _has_weird_chars(text):
        return False
    if text.count("“") != text.count("”") or text.count("「") != text.count("」") \
            or text.count("『") != text.count("』") or text.count('"') % 2 != 0:
        return False
    if re.search(r"(.)\1{4,}", text):
        return False
    if re.search(r"(.{2,6})\1{2,}", text):
        return False
    if re.search(r"[?？]{2,}", text):
        return False
    low = text.lower()
    bads = (
        "silence", "slience", "closed", "skip", "```", "**", "##", "http", "www.", "<|",
        "[", "]", "{", "}", "a:", "q:", "a：", "q：", "作为ai", "人工智能", "语言模型",
        "我可以帮", "有什么可以帮", "需要我帮", "如果你需要", "请告诉我更多", "希望对你",
        "建议您", "请问您",
    )
    if any(b in low for b in bads):
        return False
    if sum(1 for c in text if c.isascii() and c.isalpha()) > 10:
        return False
    if text.count(" ") >= 6:
        return False
    if text.endswith(("但是", "不过", "因为", "所以", "而且", "然后", "如果", "比如", "包括",
                      "以及", "还有", "或者", "虽然", "只是", "、", "，", ",")):
        return False
    return True


def _fallback_reply(contact, coalesced, direct_mode, style=None):
    """Deterministic persona-aware fallback when a tiny model output fails quality checks."""
    core = contact.get("core_profile", {}) if isinstance(contact, dict) else {}
    cid = contact.get("contact_id", "") if isinstance(contact, dict) else ""
    text = coalesced or ""

    def has(*kws):
        return any(k in text for k in kws)

    health = has("胃", "发烧", "生病", "头疼", "不舒服", "失眠", "睡不着", "医院", "夜班",
                 "过敏", "疼", "感冒", "咳嗽", "拉肚子", "犯困")
    tired = has("累", "崩溃", "难过", "烦", "哭", "加班", "熬夜", "散架", "委屈", "焦虑",
                "压力", "答辩", "撑不住", "受不了", "不想动", "疯了", "改稿", "甲方", "困")
    doing = has("在干嘛", "干嘛呢", "在吗", "忙吗", "忙啥")
    invite = has("吃饭", "聚餐", "出来", "周末", "看展", "咖啡", "坐坐", "约", "见面",
                 "好久没见", "喝一杯", "逛街", "电影", "爬山", "运动", "健身", "旅游", "旅行",
                 "打球", "跑步", "散步", "出去玩", "一起玩", "逛逛")
    good = has("开心", "升职", "拿到", "太好了", "全过", "搞定", "成了", "通过了",
               "过了", "赢了", "脱单", "优秀", "厉害")
    work = has("代码", "重构", "接口", "bug", "测试", "上线", "项目", "需求", "产品经理",
               "设计稿", "方案", "开会", "汇报", "论文", "病人", "病历", "行情")
    thanks = has("谢谢", "多谢", "辛苦了", "感谢")
    greet = has("早安", "晚安", "你好", "早上好", "晚上好", "hi", "hello")
    question = has("?", "？", "吗", "怎么", "什么", "为什么", "要不要", "行不行", "可不可以", "几点")

    if direct_mode:
        if doing:
            return _FALLBACK_DIRECT["doing"].get(cid, "刚忙完，怎么啦")
        if health:
            if cid == "zhouyisheng":
                return "先别硬扛，明早来查一下"
            if cid == "xiaoman":
                return "先喝口热的，难受就去看看医生"
            return "身体报警就别硬撑了，快去休息"
        if tired:
            return _FALLBACK_DIRECT["tired"].get(cid, "辛苦啦，先歇会儿别硬撑")
        if invite:
            if cid == "xiaoman":
                return "来店里，给你留好位置"
            if cid == "laochen":
                return "行，你定地方，别太远"
            return "行啊，你定时间地点"
        if good:
            return _FALLBACK_DIRECT["good"].get(cid, "可以啊，恭喜恭喜")
        if work:
            return _FALLBACK_DIRECT["work"].get(cid, "听起来挺折腾的，稳住")
        if thanks:
            return "跟我客气啥"
        if greet:
            return "在呢，怎么啦"
        if question:
            return "我想想，晚点回你"
        mapped = {
            "laochen": "懂了，回头细说",
            "linxia": "哈哈哈哈确实",
            "zhouyisheng": "嗯，注意休息",
            "aze": "收到，回头聊",
            "xiaoman": "好呀，我在呢",
        }
        return mapped.get(cid, "嗯嗯，我在听")

    table = _FALLBACK_COPILOT.get(style or "克制简短", _FALLBACK_COPILOT["克制简短"])
    if health:
        key = "health"
    elif tired:
        key = "tired"
    elif invite:
        key = "invite"
    elif good:
        key = "good"
    elif doing:
        key = "doing"
    elif work:
        key = "work"
    elif thanks:
        key = "thanks"
    else:
        key = "default"
    if key == "default" and question:
        return {
            "克制简短": "我看看，晚点回你",
            "温柔共情": "嗯嗯，你说，我在听",
            "轻松接梗": "让我掐指一算",
        }.get(style or "克制简短", table["default"])
    if key == "default" and greet:
        return table["default"]
    return table.get(key, table["default"])


def _cjk_set(s):
    return set(c for c in (s or "") if "\u4e00" <= c <= "\u9fff")


def _filter_llm_summary(text, reference=""):
    """Keep only well-formed 情绪/事实/事件 lines; facts/events must be relevant to the dialogue."""
    out = []
    ref = _cjk_set(reference)
    for raw in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        t = line.strip("*#`- \t")
        t = re.sub(r"^\d+[\.、\)]\s*", "", t)
        m = re.match(r"^(情绪|事实|事件)\s*[:：]\s*(.*)$", t)
        if not m:
            continue
        key = m.group(1)
        val = m.group(2).strip().strip("*#`\"“”「」 ")
        if not val or _has_weird_chars(val):
            continue
        if key == "情绪":
            if not mem_os._looks_like_mood(val):
                continue
        else:
            if key in ("事实", "事件") and len(_cjk_set(val) & ref) < 2:
                continue
            # Reject placeholder echoes and short acknowledgements (e.g. "嗯嗯，好的").
            if not mem_os._message_is_meaningful(val, min_cjk=6, min_ascii=14):
                continue
            val = val[:28]
        if val.count("“") != val.count("”"):
            continue
        out.append("%s:%s" % (key, val))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Friend sessions (logical, server-side; engine is invoked per call)
# ---------------------------------------------------------------------------
def _touch_session(cid, direct_mode):
    with FRIEND_LOCK:
        sessions = FRIEND_STATE["sessions"]
        FRIEND_STATE["clock"] += 1
        s = sessions.get(cid)
        if s is None:
            if len(sessions) >= MAX_FRIEND_SESSIONS:
                victim = min(sessions.values(), key=lambda x: x["last_active"])["contact_id"]
                sessions.pop(victim, None)
            s = {
                "contact_id": cid,
                "direct_mode": direct_mode,
                "turns": 0,
                "turns_since_consolidate": 0,
                "recent_user_lines": [],
                "prefix_len": 0,
                "total_tokens": 0,
                "last_active": 0,
                "history": [],
            }
            sessions[cid] = s
        s["direct_mode"] = direct_mode
        s["last_active"] = FRIEND_STATE["clock"]
        return s


def _session_snapshot(cid):
    with FRIEND_LOCK:
        s = FRIEND_STATE["sessions"].get(cid)
        if not s:
            return None
        return {
            "direct_mode": s["direct_mode"],
            "turns": s["turns"],
            "turns_since_consolidate": s["turns_since_consolidate"],
            "recent_user_lines": list(s["recent_user_lines"]),
            "history": [dict(h) for h in s["history"]],
            "prefix_len": s["prefix_len"],
            "total_tokens": s["total_tokens"],
        }


def _reset_session(cid):
    with FRIEND_LOCK:
        sessions = FRIEND_STATE["sessions"]
        if not cid:
            sessions.clear()
            return True
        return sessions.pop(cid, None) is not None


def _sessions_payload():
    with FRIEND_LOCK:
        sessions = sorted(FRIEND_STATE["sessions"].values(), key=lambda s: s["last_active"])
        return {
            "max_sessions": MAX_FRIEND_SESSIONS,
            "sessions": [{
                "contact_id": s["contact_id"],
                "turns": s["turns"],
                "prefix_tokens": s["prefix_len"],
                "total_tokens": s["total_tokens"],
                "kv_mb": 0.0,
            } for s in sessions],
        }


def _contacts_payload():
    mem = STATE["mem"]
    items = mem.list_all()
    with FRIEND_LOCK:
        sessions = FRIEND_STATE["sessions"]
        out = []
        for m in items:
            core = m["core_profile"]
            state = m["emotional_state"]
            sess = sessions.get(m["contact_id"])
            out.append({
                "contact_id": m["contact_id"],
                "nickname": core.get("nickname", ""),
                "profession": core.get("profession", ""),
                "status_tag": core.get("status_tag", ""),
                "personality": core.get("personality", ""),
                "reply_habit": core.get("reply_habit", ""),
                "how_we_met": core.get("how_we_met", ""),
                "current_mood": state.get("current_mood", "平静"),
                "intimacy_score": state.get("intimacy_score", 72),
                "facts_count": len(core.get("facts", [])),
                "episodes_count": len(m.get("episodic_timeline", [])),
                "session_tokens": sess["total_tokens"] if sess else 0,
            })
        return {"contacts": out}


def _rss_mb():
    rss = 0.0
    hwm = 0.0
    try:
        out = subprocess.check_output(
            ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL, timeout=1.5,
        ).decode("ascii", "ignore").strip()
        if out:
            rss = float(out.split()[0]) / 1024.0
    except Exception:
        rss = 0.0
    try:
        import resource
        v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        hwm = v / (1024.0 * 1024.0) if platform.system() == "Darwin" else v / 1024.0
    except Exception:
        hwm = rss
    if hwm < rss:
        hwm = rss
    return round(rss, 2), round(hwm, 2)


def _friend_model_path(model_key=None):
    for key in ([model_key] if model_key else []) + ["1.5b", "0.5b"]:
        if key in MODEL_CANDIDATES:
            p = find_model(key)
            if p:
                return key, p
    return None, None


def _health_friend_payload():
    rss, hwm = _rss_mb()
    key, path = _friend_model_path(None)
    with FRIEND_LOCK:
        active = len(FRIEND_STATE["sessions"])
    return {
        "status": "ok",
        "version": "v2.1",
        "model": path or "",
        "active_sessions": active,
        "max_sessions": MAX_FRIEND_SESSIONS,
        "total_contacts": STATE["mem"].count() if STATE["mem"] else 0,
        "vm_rss_mb": rss,
        "vm_hwm_mb": hwm,
    }


def _shots_text(shots):
    return "".join(
        "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n" % (u, a)
        for u, a in shots
    )


def _build_friend_prompt(cid, direct_mode, coalesced, history, style_idx=None,
                         budget=FRIEND_PROMPT_BUDGET):
    tok = STATE["tokenizer"]
    card = STATE["mem"].compile_card(cid, direct_mode)
    if direct_mode:
        sys_text = FRIEND_DIRECT_SYS + card
        shots = FRIEND_DIRECT_SHOTS
    else:
        _, style_line, shots = FRIEND_COPILOT_STYLES[style_idx or 0]
        sys_text = FRIEND_COPILOT_SYS + style_line + card
    prefix = "<|im_start|>system\n" + sys_text + "<|im_end|>\n" + _shots_text(shots)
    tail = "<|im_start|>user\n" + coalesced + "<|im_end|>\n<|im_start|>assistant\n"
    budget = max(160, int(budget))
    prefix_n = len(tok.encode(prefix, add_special_tokens=False).ids)
    used = prefix_n + len(tok.encode(tail, add_special_tokens=False).ids)

    pairs = []
    hist = history or []
    i = 0
    while i + 1 < len(hist):
        a, b = hist[i], hist[i + 1]
        if a.get("role") == "user" and b.get("role") == "assistant":
            pairs.append((a.get("content", ""), b.get("content", "")))
            i += 2
        else:
            i += 1
    chosen = []
    for u, a in reversed(pairs):
        if not u or not a:
            continue
        seg = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n" % (u, a)
        n = len(tok.encode(seg, add_special_tokens=False).ids)
        if used + n > budget:
            break
        chosen.append(seg)
        used += n
    hist_text = "".join(reversed(chosen))
    prompt = prefix + hist_text + tail
    prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
    return prompt, prompt_ids, prefix_n, len(hist_text) > 0


def _engine_generate(model_key, prompt, gen_len, rep_penalty=1.15, threads=4,
                     temperature=0.0, top_p=0.9, seed=0, timeout=120.0):
    """Run one synchronous `bitlut_cli --generate` call.

    The caller MUST hold GEN_LOCK. The child process is published through
    CURRENT so /api/stop and /api/shutdown can terminate it.
    """
    cli = STATE["cli"]
    model_path = find_model(model_key) if model_key in MODEL_CANDIDATES else None
    if not cli_ready() or not model_path:
        return {"ok": False, "error": "模型或推理引擎不可用"}
    tok = STATE["tokenizer"]
    prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids:
        return {"ok": False, "error": "提示词为空"}
    cmd = [
        cli, "--model", model_path,
        "--threads", str(max(1, min(8, int(threads or 4)))),
        "--generate", "--gen-len", str(max(1, int(gen_len))),
        "--rep-penalty", _fmt_num(rep_penalty),
        "--prompt-ids", ",".join(str(x) for x in prompt_ids),
    ]
    if temperature and float(temperature) > 0.02:
        cmd += ["--temperature", _fmt_num(temperature), "--top-p", _fmt_num(top_p), "--seed", str(int(seed) or 1)]
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=engine_env(), cwd=os.path.dirname(cli) or None,
        )
    except OSError as e:
        return {"ok": False, "error": "无法启动推理引擎: %s" % e}
    with CURRENT_LOCK:
        CURRENT["proc"] = proc
    timed_out = False
    out = err = ""
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_proc(proc)
        try:
            out, err = proc.communicate(timeout=2.0)
        except Exception:
            pass
    except Exception as e:  # noqa: BLE001
        kill_proc(proc)
        err = str(e)
    wall_ms = (time.time() - t0) * 1000.0
    with CURRENT_LOCK:
        stopped = bool(CURRENT.get("stop"))
        if CURRENT.get("proc") is proc:
            CURRENT["proc"] = None
    if stopped:
        return {"ok": False, "stopped": True, "error": "已停止", "wall_ms": round(wall_ms, 2)}
    if timed_out:
        return {"ok": False, "error": "推理超时，请重试或切换到 0.5B", "wall_ms": round(wall_ms, 2)}
    if proc.returncode != 0:
        detail = (err or "").strip()[-300:]
        return {"ok": False, "error": "推理引擎异常退出（代码 %s）%s" % (proc.returncode, ("：" + detail) if detail else ""),
                "wall_ms": round(wall_ms, 2)}
    js = None
    for line in reversed((out or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                js = json.loads(line)
                if isinstance(js, dict) and "gen_ids" in js:
                    break
                js = None
            except ValueError:
                js = None
    if js is None:
        return {"ok": False, "error": "推理引擎输出无法解析", "wall_ms": round(wall_ms, 2)}
    gen_ids = [int(x) for x in js.get("gen_ids", [])]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    ttft = float(js.get("ttft_ms", 0.0) or 0.0)
    return {
        "ok": True,
        "text": text,
        "gen_ids": gen_ids,
        "tokens": len(gen_ids),
        "prefill_ms": round(ttft, 2),
        "latency_ms": round(max(0.0, wall_ms - ttft), 2),
        "wall_ms": round(wall_ms, 2),
        "prompt_tokens": len(prompt_ids),
        "decode_tok_s": float(js.get("decode_tok_s", 0.0) or 0.0),
    }


def _stop_requested():
    with CURRENT_LOCK:
        return bool(CURRENT.get("stop"))


def _consolidate_core(cid, run_llm, model_key, threads):
    """Merge recent user lines into Mem-OS; optionally distill via local engine.

    Caller should hold GEN_LOCK when run_llm=True (so CURRENT is owned by caller).
    """
    with FRIEND_LOCK:
        sess = FRIEND_STATE["sessions"].get(cid)
        recent = list(sess["recent_user_lines"]) if sess else []
        hist_users = []
        if sess:
            hist_users = [
                h.get("content", "") for h in sess["history"]
                if h.get("role") == "user" and h.get("content") and h.get("content") != "[SILENCE]"
            ]
    if not recent and hist_users:
        recent = hist_users[-4:]

    llm_out = ""
    meaningful_recent = [
        x for x in recent
        if mem_os._message_is_meaningful(x, min_cjk=6, min_ascii=14)
    ]
    if run_llm and meaningful_recent:
        prompt = (
            "<|im_start|>system\n从下面对话中提取三条极简记忆，严格按三行输出：\n"
            "情绪:两到四字\n事实:一句话关键事实\n事件:一句话近期事件<|im_end|>\n"
            "<|im_start|>user\n" + "\n".join(meaningful_recent) + "\n<|im_end|>\n<|im_start|>assistant\n"
        )
        res = _engine_generate(
            model_key, prompt, gen_len=96, rep_penalty=1.12, threads=threads,
            temperature=0.2, top_p=0.85, seed=20261229, timeout=120.0,
        )
        if res.get("ok"):
            llm_out = _filter_llm_summary(res.get("text", ""), "\n".join(meaningful_recent))

    merged = STATE["mem"].consolidate_merge(cid, recent, llm_out)
    with FRIEND_LOCK:
        sess = FRIEND_STATE["sessions"].get(cid)
        if sess:
            sess["turns_since_consolidate"] = 0
            sess["recent_user_lines"] = []
    return merged


def _friend_chat_turn(req, direct):
    """Handle /v1/chat/send (direct friend roleplay) or /v1/chat/suggest (copilot).

    Returns (http_code, payload_dict).
    """
    try:
        raw_cid = req.get("contact_id") or "laochen"
        cid = mem_os.sanitize_id(raw_cid)
        msgs_in = req.get("messages")
        msgs = []
        if isinstance(msgs_in, list):
            for x in msgs_in:
                if isinstance(x, str) and x.strip():
                    msgs.append(x.strip()[:300])
        single = req.get("message")
        if not msgs and isinstance(single, str) and single.strip():
            msgs.append(single.strip()[:300])
        msgs = msgs[:8]
        coalesced = _coalesce_messages(msgs)
        if len(coalesced) > 400:
            coalesced = coalesced[:400]
        force = bool(req.get("force", False))
        model_key = str(req.get("model", "1.5b") or "1.5b").lower().strip()
        if model_key not in MODEL_CANDIDATES:
            raise ValueError("未知模型: %s" % model_key)
        threads = max(1, min(8, int(req.get("threads", STATE.get("default_threads", 4)))))
        if direct:
            num_candidates = 1
        else:
            num_candidates = max(1, min(3, int(req.get("num_candidates", 2))))
        max_tokens = max(8, min(48, int(req.get("max_tokens", 36))))
        if direct:
            max_tokens = min(max_tokens, 32)
        has_temp = "temperature" in req and req.get("temperature") is not None
        temperature = 0.0
        if has_temp:
            try:
                tval = float(req.get("temperature"))
            except (TypeError, ValueError):
                tval = 0.0
            if tval > 0.02:
                temperature = max(0.25, min(1.0, tval))
        top_p = max(0.05, min(1.0, float(req.get("top_p", 0.9) or 0.9)))
        seed = int(float(req.get("seed", 0) or 0))
    except (TypeError, ValueError) as e:
        return 400, {"error": str(e)}

    mem = STATE["mem"]
    contact = mem.get_memory(cid)  # creates contact file on first use, like the reference
    resp = {
        "contact_id": cid,
        "should_reply": True,
        "reason": "normal_chat",
        "suggested_action": "",
        "coalesced_input": coalesced,
        "prefill_ms": 0.0,
        "session_tokens": 0,
        "consolidated": False,
        "reply": "",
        "latency_ms": 0.0,
        "candidates": [],
        "model": model_key,
    }

    gd = _evaluate_rule_gate(msgs, coalesced)
    if not force and not gd[0]:
        should, reason, action = gd
        resp["should_reply"] = False
        resp["reason"] = reason
        if direct and reason != "empty_message":
            resp["suggested_action"] = "对方已读（正在忙）"
        else:
            resp["suggested_action"] = action
        snap = _session_snapshot(cid)
        resp["session_tokens"] = snap["total_tokens"] if snap else 0
        return 200, resp

    if not cli_ready():
        return 500, {"error": "推理引擎 bitlut_cli 不可用，请重新安装或编译。"}
    if not find_model(model_key):
        return 404, {"error": "未找到 %s 模型权重，请点击右上角「组件向导」安装。" % model_key.upper()}

    if not GEN_LOCK.acquire(blocking=False):
        return 409, {"error": "上一次回复仍在生成中，请先点击「停止」或等它结束。"}

    try:
        with CURRENT_LOCK:
            CURRENT["stop"] = False
        _touch_session(cid, direct)
        snap = _session_snapshot(cid)

        if direct:
            style_defs = [(contact["core_profile"].get("profession") or "好友", None)]
        else:
            style_defs = [
                (FRIEND_COPILOT_STYLES[i][0], i) for i in range(num_candidates)
            ]

        candidates = []
        first_prefill = 0.0
        prompt_tokens = 0
        prefix_len = 0
        model_silenced = False
        stopped = False
        last_error = ""

        for idx, (style_name, style_idx) in enumerate(style_defs):
            if _stop_requested():
                stopped = True
                break
            prompt, _pids, prefix_n, _has_hist = _build_friend_prompt(
                cid, direct, coalesced, snap["history"], style_idx=style_idx,
            )
            res = _engine_generate(
                model_key, prompt, gen_len=max_tokens, rep_penalty=1.15, threads=threads,
                temperature=temperature, top_p=top_p, seed=(seed + idx) if seed else 0,
            )
            if res.get("stopped"):
                stopped = True
                break
            if not res.get("ok"):
                last_error = res.get("error", "推理失败")
                if idx == 0:
                    return 500, {"error": last_error}
                continue
            if idx == 0:
                first_prefill = float(res.get("prefill_ms", 0.0))
                prompt_tokens = int(res.get("prompt_tokens", 0))
                prefix_len = prefix_n
            raw = res.get("text", "")
            silence_raw = _is_model_silence_raw(raw)
            if idx == 0 and not force and gd[1] == "normal_chat" and model_key == "1.5b" and silence_raw:
                model_silenced = True
                break
            cleaned = "" if silence_raw else _clean_reply_text(raw)
            fallback = False
            valid = (not silence_raw) and _reply_quality_ok(cleaned)
            if valid and model_key == "0.5b":
                # The 2-bit 0.5B model is fast but noisy at roleplay. Only accept a short
                # reply whose wording mostly comes from the user's message; anything rambling,
                # off-topic or loosely stitched falls back to the deterministic rule reply.
                out_cjk = _cjk_set(cleaned)
                overlap = len(out_cjk & _cjk_set(coalesced))
                valid = (len(cleaned) <= 14 and overlap >= 3
                         and overlap >= 0.6 * max(1, len(out_cjk)))
            if valid:
                text = cleaned
            else:
                text = _fallback_reply(contact, coalesced, direct, style=style_name)
                fallback = True
            candidates.append({
                "style": style_name,
                "text": text,
                "latency_ms": round(float(res.get("latency_ms", 0.0)), 2),
                "tokens": int(res.get("tokens", 0)),
                "fallback": fallback,
            })

        if stopped:
            with CURRENT_LOCK:
                CURRENT["stop"] = False
            resp["should_reply"] = False
            resp["reason"] = "stopped"
            resp["suggested_action"] = "已停止生成"
            resp["candidates"] = []
            snap = _session_snapshot(cid)
            resp["session_tokens"] = snap["total_tokens"] if snap else 0
            return 200, resp

        if model_silenced or not candidates:
            with FRIEND_LOCK:
                sess = FRIEND_STATE["sessions"].get(cid)
                if sess:
                    sess["turns"] += 1
                    sess["total_tokens"] = prompt_tokens + 2
                    if coalesced:
                        sess["history"].append({"role": "user", "content": coalesced})
                        sess["history"].append({"role": "assistant", "content": "[SILENCE]"})
                        if len(sess["history"]) > 16:
                            sess["history"] = sess["history"][-16:]
            resp["should_reply"] = False
            resp["reason"] = "model_silence_gate"
            resp["suggested_action"] = "对方已读（正在忙）" if direct else "话题已自然结束，建议不回"
            resp["candidates"] = []
            resp["session_tokens"] = prompt_tokens + 2
            return 200, resp

        resp["should_reply"] = True
        resp["reason"] = gd[1]
        resp["suggested_action"] = ""
        resp["candidates"] = [{
            "style": c["style"],
            "text": c["text"],
            "latency_ms": c["latency_ms"],
            "tokens": c["tokens"],
            "fallback": c["fallback"],
        } for c in candidates]
        resp["reply"] = candidates[0]["text"]
        resp["latency_ms"] = candidates[0]["latency_ms"]
        resp["prefill_ms"] = round(first_prefill, 2)

        auto_consolidate = False
        with FRIEND_LOCK:
            sess = FRIEND_STATE["sessions"].get(cid)
            if sess:
                sess["turns"] += 1
                sess["turns_since_consolidate"] += 1
                sess["recent_user_lines"].append(coalesced)
                if len(sess["recent_user_lines"]) > 6:
                    sess["recent_user_lines"] = sess["recent_user_lines"][-6:]
                if coalesced:
                    sess["history"].append({"role": "user", "content": coalesced})
                    sess["history"].append({"role": "assistant", "content": candidates[0]["text"]})
                    if len(sess["history"]) > 16:
                        sess["history"] = sess["history"][-16:]
                sess["prefix_len"] = prefix_len
                sess["total_tokens"] = prompt_tokens + int(candidates[0]["tokens"])
                resp["session_tokens"] = sess["total_tokens"]
                if sess["turns_since_consolidate"] >= 2:
                    auto_consolidate = True
        if auto_consolidate:
            _consolidate_core(cid, False, model_key, threads)
            resp["consolidated"] = True
            snap = _session_snapshot(cid)
            if snap:
                resp["session_tokens"] = snap["total_tokens"]
        return 200, resp
    finally:
        GEN_LOCK.release()


def _consolidate_endpoint(req):
    raw_cid = req.get("contact_id") or "laochen"
    cid = mem_os.sanitize_id(raw_cid)
    run_llm = bool(req.get("run_llm", True))
    threads = max(1, min(8, int(req.get("threads", STATE.get("default_threads", 4)) or 4)))
    req_model = str(req.get("model", "1.5b") or "1.5b").lower().strip()
    model_key, _ = _friend_model_path(req_model if req_model in MODEL_CANDIDATES else "1.5b")
    STATE["mem"].get_memory(cid)  # ensure exists
    if not GEN_LOCK.acquire(blocking=False):
        return 409, {"error": "上一次回复仍在生成中，请稍候再整理记忆。"}
    try:
        with CURRENT_LOCK:
            CURRENT["stop"] = False
        merged = _consolidate_core(cid, bool(run_llm and model_key), model_key or "1.5b", threads)
        return 200, merged
    finally:
        with CURRENT_LOCK:
            CURRENT["proc"] = None
            CURRENT["stop"] = False
        GEN_LOCK.release()


class ChatHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        try:
            extra = ""
            try:
                ua = self.headers.get("User-Agent", "")
                org = self.headers.get("Origin", "")
                if ua or org:
                    extra = " [ua=%s%s]" % (ua[:120], (" origin=" + org) if org else "")
            except Exception:
                pass
            sys.stdout.write("[http] " + (fmt % args) + extra + "\n")
            sys.stdout.flush()
        except Exception:
            pass

    # -- helpers -----------------------------------------------------------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _send_json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _read_json(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            n = 0
        if n > 8 * 1024 * 1024:
            self._send_json(413, {"error": "请求内容过大"})
            return None
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "请求格式错误"})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"error": "请求格式错误"})
            return None
        return data

    def _origin_ok(self):
        """Reject cross-origin browser requests (CSRF / DNS rebinding guard)."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        port = self.server.server_address[1]
        return origin in ("http://127.0.0.1:%d" % port, "http://localhost:%d" % port)

    def _client_gone(self):
        """True if the peer closed the SSE connection (detects Stop / tab close during prefill)."""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if not r:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except Exception:
            return True

    def _query(self):
        q = self.path.split("?", 1)[1] if "?" in self.path else ""
        out = {}
        for part in q.split("&"):
            if not part:
                continue
            k, _, v = part.partition("=")
            try:
                out[urllib.parse.unquote_plus(k)] = urllib.parse.unquote_plus(v)
            except Exception:
                out[k] = v
        return out

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                with open(STATE["html"], "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(404, "index.html 不存在", "text/plain; charset=utf-8")
            return
        if path == "/api/models":
            self._send_json(200, get_status_payload())
            return
        if path == "/api/health":
            models = {key: model_info(key)["available"] for key in MODEL_CANDIDATES}
            self._send_json(200, {
                "ok": cli_ready() and any(models.values()),
                "app": APP_ID,
                "version": VERSION,
                "busy": GEN_LOCK.locked(),
                "models": models,
            })
            return
        if path == "/health":
            self._send_json(200, _health_friend_payload())
            return
        if path == "/v1/contacts":
            self._send_json(200, _contacts_payload())
            return
        if path == "/v1/memory":
            q = self._query()
            cid = q.get("contact_id") or "laochen"
            self._send_json(200, STATE["mem"].get_memory(cid))
            return
        if path == "/v1/sessions":
            self._send_json(200, _sessions_payload())
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send_json(404, {"error": "not found"})

    # -- POST --------------------------------------------------------------
    def _read_request_json(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return {}
        return self._read_json()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        # Drain the body first so keep-alive connections stay clean.
        req = self._read_json()
        if req is None:
            return
        if not self._origin_ok():
            self._send_json(403, {"error": "forbidden origin"})
            return

        if path == "/api/shutdown":
            proc = request_stop()
            kill_proc(proc)
            self._send_json(200, {"ok": True})
            threading.Thread(target=lambda: (time.sleep(0.25), os._exit(0)), daemon=True).start()
            return

        if path == "/api/stop":
            proc = request_stop()
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._send_json(200, {"ok": True})
            return

        if path == "/api/setup":
            self._handle_setup()
            return

        if path == "/api/chat":
            self._handle_chat(req)
            return

        # -- Friends Circle / Mem-OS endpoints (BitLUT-Chat v2.1 compatible) --
        try:
            if path == "/v1/memory/update":
                cid = req.get("contact_id") or "laochen"
                self._send_json(200, STATE["mem"].apply_update(cid, req))
                return
            if path == "/v1/memory/consolidate":
                code, payload = _consolidate_endpoint(req)
                self._send_json(code, payload)
                return
            if path == "/v1/contact/create":
                name = str(req.get("name") or "").strip()
                if not name:
                    self._send_json(400, {"error": "请填写好友昵称"})
                    return
                created = STATE["mem"].create_contact(
                    requested_id=str(req.get("contact_id") or "").strip(),
                    name=name,
                    profession=str(req.get("profession") or ""),
                    status_tag=str(req.get("status_tag") or ""),
                    personality=str(req.get("personality") or ""),
                    reply_habit=str(req.get("reply_habit") or ""),
                    how_we_met=str(req.get("how_we_met") or ""),
                )
                self._send_json(200, created)
                return
            if path == "/v1/contact/delete":
                cid = self._query().get("contact_id") or str(req.get("contact_id") or "")
                cid = mem_os.sanitize_id(cid) if cid else ""
                ok = bool(cid) and STATE["mem"].delete_contact(cid)
                if cid:
                    _reset_session(cid)
                self._send_json(200, {"status": "ok", "deleted": ok})
                return
            if path == "/v1/session/reset":
                raw_cid = str(req.get("contact_id") or "")
                cid = mem_os.sanitize_id(raw_cid) if raw_cid else ""
                ok = _reset_session(cid)
                self._send_json(200, {"status": "ok", "reset": ok, "contact_id": cid})
                return
            if path == "/v1/chat/send":
                code, payload = _friend_chat_turn(req, direct=True)
                self._send_json(code, payload)
                return
            if path == "/v1/chat/suggest":
                code, payload = _friend_chat_turn(req, direct=False)
                self._send_json(code, payload)
                return
        except Exception as e:  # noqa: BLE001
            self._send_json(500, {"error": "服务内部错误: %s" % e})
            return

        self._send_json(404, {"error": "not found"})

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        req = self._read_request_json()
        if req is None:
            return
        if not self._origin_ok():
            self._send_json(403, {"error": "forbidden origin"})
            return
        if path == "/v1/contact/delete":
            cid = self._query().get("contact_id") or str(req.get("contact_id") or "")
            cid = mem_os.sanitize_id(cid) if cid else ""
            ok = bool(cid) and STATE["mem"].delete_contact(cid)
            if cid:
                _reset_session(cid)
            self._send_json(200, {"status": "ok", "deleted": ok})
            return
        self._send_json(404, {"error": "not found"})

    # -- setup wizard ------------------------------------------------------
    def _handle_setup(self):
        if not SETUP_LOCK.acquire(blocking=False):
            self._send_json(409, {"error": "正在扫描或安装中，请稍候…"})
            return
        try:
            lines = []
            setup_weights.run_setup(
                install_dirs=[STATE["install_dir"]],
                search_dirs=STATE["setup_search_dirs"],
                model_dirs=STATE["models_dirs"],
                log=lines.append,
            )
            payload = get_status_payload()
            payload["log"] = "\n".join(lines).strip()
            self._send_json(200, payload)
        except Exception as e:  # noqa: BLE001
            self._send_json(500, {"error": "安装检测失败: %s" % e})
        finally:
            SETUP_LOCK.release()

    # -- chat (SSE) --------------------------------------------------------
    def _handle_chat(self, req):
        try:
            model_key = str(req.get("model", "1.5b")).lower().strip()
            if model_key not in MODEL_CANDIDATES:
                raise ValueError("未知模型: %s" % model_key)
            context_mode = "manual" if str(req.get("context_mode", "auto")).lower() == "manual" else "auto"
            max_context = max(256, min(4096, int(req.get("max_context", 1024))))
            max_new = max(1, min(1024, int(req.get("max_new_tokens", 256))))
            rep_penalty = max(0.5, min(2.0, float(req.get("rep_penalty", 1.05))))
            threads = max(1, min(8, int(req.get("threads", 2))))
            msgs = normalize_messages(req.get("messages"))
        except (TypeError, ValueError) as e:
            self._send_json(400, {"error": str(e)})
            return

        cli = STATE["cli"]
        if not cli_ready():
            self._send_json(500, {"error": "推理引擎 bitlut_cli 不可用，请重新安装或编译。"})
            return
        model_path = find_model(model_key)
        if not model_path:
            self._send_json(404, {"error": "未找到 %s 模型权重，请点击右上角「组件向导」安装。" % model_key.upper()})
            return

        if not GEN_LOCK.acquire(blocking=False):
            self._send_json(409, {"error": "上一次回复仍在生成中，请先点击「停止」或等它结束。"})
            return

        proc = None
        started = False
        try:
            tok = STATE["tokenizer"]
            budget = prompt_budget(context_mode, max_context, max_new)
            prompt_ids, trimmed = build_prompt_ids(tok, msgs, budget)
            if not prompt_ids:
                self._send_json(400, {"error": "消息为空"})
                return
            cmd = [
                cli, "--model", model_path,
                "--threads", str(threads),
                "--generate", "--stream",
                "--gen-len", str(max_new),
                "--rep-penalty", ("%.3f" % rep_penalty).rstrip("0").rstrip(".") or "0",
                "--prompt-ids", ",".join(str(x) for x in prompt_ids),
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    env=engine_env(),
                    cwd=os.path.dirname(cli) or None,
                )
            except OSError as e:
                self._send_json(500, {"error": "无法启动推理引擎: %s" % e})
                return

            with CURRENT_LOCK:
                CURRENT["proc"] = proc
                CURRENT["stop"] = False

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            started = True

            closed = [False]

            def ev(obj):
                if closed[0]:
                    return False
                try:
                    self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    closed[0] = True
                    return False

            # Reader threads: engine stdout -> queue, stderr -> bounded buffer.
            q = queue.Queue()
            err_lines = []

            def read_stdout():
                try:
                    for line in proc.stdout:
                        q.put(line)
                except Exception:
                    pass
                finally:
                    q.put(None)

            def read_stderr():
                try:
                    for line in proc.stderr:
                        if len(err_lines) < 30:
                            err_lines.append(line.rstrip())
                except Exception:
                    pass

            threading.Thread(target=read_stdout, daemon=True).start()
            threading.Thread(target=read_stderr, daemon=True).start()

            t0 = time.time()
            decoder = tok.stream_decoder()
            gen_count = 0
            t_first = None
            stopped = False

            def stop_engine():
                with CURRENT_LOCK:
                    CURRENT["stop"] = True
                try:
                    if proc.poll() is None:
                        proc.terminate()
                except Exception:
                    pass

            while True:
                if closed[0] or CURRENT.get("stop"):
                    stopped = True
                    stop_engine()
                    break
                if self._client_gone():
                    closed[0] = True
                    stop_engine()
                    break
                try:
                    line = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                s = line.strip()
                if not s:
                    continue
                if s.startswith("PRE "):
                    parts = s.split()
                    if len(parts) == 3:
                        try:
                            if not ev({"type": "pre", "done": int(parts[1]), "total": int(parts[2])}):
                                stop_engine()
                                break
                        except ValueError:
                            pass
                    continue
                if not s.isdigit():
                    continue
                tid = int(s)
                if tid in EOS_IDS:
                    stop_engine()
                    break
                gen_count += 1
                delta = decoder.feed(tid)
                if delta:
                    if t_first is None:
                        t_first = time.time()
                    if not ev({"type": "token", "text": delta}):
                        stop_engine()
                        break

            rc = proc.wait()
            if not stopped:
                tail = decoder.flush()
                if tail and not closed[0]:
                    ev({"type": "token", "text": tail})
            stopped = stopped or bool(CURRENT.get("stop"))
            if not closed[0]:
                if rc != 0 and gen_count == 0 and not stopped:
                    detail = "\n".join(err_lines).strip()[-400:]
                    ev({"type": "error", "message": "推理引擎异常退出（代码 %d）%s" % (rc, ("：" + detail) if detail else "")})
                else:
                    ev({
                        "type": "done",
                        "used_ctx": len(prompt_ids) + gen_count,
                        "prompt_tokens": len(prompt_ids),
                        "gen_tokens": gen_count,
                        "trimmed": trimmed,
                        "ttft_ms": int((t_first - t0) * 1000) if t_first else None,
                        "wall": round(time.time() - t0, 2),
                        "stopped": stopped,
                    })
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            if not started:
                try:
                    self._send_json(500, {"error": str(e)})
                except Exception:
                    pass
        finally:
            kill_proc(proc)
            with CURRENT_LOCK:
                if CURRENT.get("proc") is proc:
                    CURRENT["proc"] = None
                    CURRENT["stop"] = False
            GEN_LOCK.release()


def _find_free_server(host, port, tries):
    last_err = None
    ports = [port + i for i in range(max(1, tries))] if port else [0]
    for p in ports:
        try:
            return ChatHTTPServer((host, p), Handler)
        except OSError as e:
            last_err = e
            if e.errno in (errno.EADDRINUSE, 48, 98):
                continue
            raise
    raise SystemExit("端口 %s~%s 均被占用，无法启动服务（%s）" % (ports[0], ports[-1], last_err))


def _dedup_paths(paths):
    out = []
    for p in paths:
        if not p:
            continue
        ap = os.path.abspath(os.path.expanduser(p))
        if ap not in out:
            out.append(ap)
    return out


def main():
    ap = argparse.ArgumentParser(description="BitLUT-Edge v4.1 本地 Web 对话服务（纯 Python 标准库）")
    ap.add_argument("--port", type=int, default=8765, help="起始端口（被占用时自动顺延，0 表示随机）")
    ap.add_argument("--port-tries", type=int, default=12, help="端口被占用时顺延尝试的次数")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-open", action="store_true", help="启动后不自动打开浏览器")
    ap.add_argument("--cli", default=os.path.join(ROOT, "bitlut_cli"), help="bitlut_cli 推理引擎路径")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct", "tokenizer.json"))
    ap.add_argument("--html", default=os.path.join(APP_DIR, "index.html"), help="聊天页面路径")
    ap.add_argument("--models-dir", action="append", default=[], help="模型权重搜索目录（可多次指定，按顺序查找）")
    ap.add_argument("--install-dir", default="", help="组件向导安装模型的目标目录（默认 exports/）")
    ap.add_argument("--setup-search", action="append", default=[], help="组件向导额外扫描目录（Downloads/桌面 自动加入）")
    ap.add_argument("--data-dir", default="", help="好友圈 / Mem-OS 数据目录（默认 ~/Library/Application Support/BitLUT-Edge，或环境变量 BITLUT_DATA_DIR）")
    ap.add_argument("--version", action="store_true", help="打印版本号后退出")
    args = ap.parse_args()

    if args.version:
        print(VERSION)
        return

    install_dir = os.path.abspath(os.path.expanduser(args.install_dir)) if args.install_dir else os.path.join(ROOT, "exports")
    models_dirs = _dedup_paths([install_dir] + list(args.models_dir) + [os.path.join(ROOT, "exports"), ROOT])
    search_dirs = _dedup_paths(
        list(setup_weights.default_search_dirs(install_dir))
        + models_dirs
        + list(args.setup_search)
    )

    cli_path = os.path.abspath(os.path.expanduser(args.cli))
    tok_path = os.path.abspath(os.path.expanduser(args.tokenizer))
    html_path = os.path.abspath(os.path.expanduser(args.html))

    missing = []
    if not os.path.isfile(tok_path):
        missing.append("分词器文件: %s" % tok_path)
    if not os.path.isfile(html_path):
        missing.append("页面文件: %s" % html_path)
    if missing:
        sys.stderr.write("启动失败，缺少以下文件:\n  - " + "\n  - ".join(missing) + "\n")
        sys.exit(2)

    data_dir = os.path.abspath(os.path.expanduser(args.data_dir)) if args.data_dir else default_data_dir()

    STATE["cli"] = cli_path
    STATE["html"] = html_path
    STATE["models_dirs"] = models_dirs
    STATE["install_dir"] = install_dir
    STATE["setup_search_dirs"] = search_dirs
    STATE["data_dir"] = data_dir

    t0 = time.time()
    STATE["tokenizer"] = QwenTokenizer(tok_path)
    print("分词器已加载 (%.2fs)" % (time.time() - t0), flush=True)
    STATE["mem"] = mem_os.MemOS(data_dir)
    print("Mem-OS 已加载: %d 位好友 (数据目录: %s)" % (STATE["mem"].count(), data_dir), flush=True)

    srv = _find_free_server(args.host, args.port, args.port_tries)
    port = srv.server_address[1]
    url = "http://127.0.0.1:%d/" % port
    print("BitLUT-Edge v%s 已启动: %s  (在页面点击「退出」或按 Ctrl+C 关闭)" % (VERSION, url), flush=True)
    print("模型目录: %s" % ", ".join(models_dirs), flush=True)

    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    def _on_term(signum, frame):
        kill_proc(current_proc())
        os._exit(0)

    sigs = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        sigs.append(signal.SIGHUP)
    for sig in sigs:
        try:
            signal.signal(sig, _on_term)
        except Exception:
            pass

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        kill_proc(current_proc())


if __name__ == "__main__":
    main()
