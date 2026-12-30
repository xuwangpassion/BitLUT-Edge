#!/usr/bin/env python3
"""Mem-OS three-layer memory store for the BitLUT-Edge Friends Circle.

Pure Python standard library (3.8+). Mirrors the behaviour of the original
BitLUT-Chat `memory_manager.hpp`:

  Layer 1  core_profile      nickname / profession / personality / taboos / facts (<=10)
  Layer 2  emotional_state   current_mood / recent_topic / intimacy_score (0..100)
  Layer 3  episodic_timeline timestamped events with importance + decay (<=12)

Each contact is persisted as ``<data_dir>/memory/<contact_id>.json`` so user
data lives outside the signed .app bundle on macOS.
"""
import copy
import json
import os
import re
import threading
import time

MAX_FACTS = 10
MAX_EPISODES = 12

DEFAULT_ORDER = ["laochen", "linxia", "zhouyisheng", "aze", "xiaoman"]

DEFAULT_SEEDS = [
    {
        "contact_id": "laochen",
        "nickname": "老陈",
        "profession": "后端程序员",
        "status_tag": "重构代码中",
        "personality": "理性、毒舌但靠谱，爱聊代码、需求和算力吐槽",
        "reply_habit": "极简短句吐槽，不超过15字",
        "how_we_met": "大学室友",
        "current_mood": "摸鱼",
        "intimacy_score": 86,
        "taboo": "别发长篇大论",
    },
    {
        "contact_id": "linxia",
        "nickname": "林夏",
        "profession": "独立视觉设计师",
        "status_tag": "熬夜改稿",
        "personality": "审美在线、有点丧但很会接梗，感性松弛",
        "reply_habit": "口语轻松爱接梗，偶尔吐槽甲方",
        "how_we_met": "前同事",
        "current_mood": "微丧",
        "intimacy_score": 82,
        "taboo": "别说教",
    },
    {
        "contact_id": "zhouyisheng",
        "nickname": "周医生",
        "profession": "三甲医院住院医",
        "status_tag": "刚下夜班",
        "personality": "克制冷静、话极少，总在不经意间叮嘱作息和肠胃",
        "reply_habit": "话极少、干脆直接，带一点医学叮嘱",
        "how_we_met": "老同学",
        "current_mood": "疲惫",
        "intimacy_score": 84,
        "taboo": "别敷衍身体警报",
    },
    {
        "contact_id": "aze",
        "nickname": "阿泽",
        "profession": "二级市场研究员",
        "status_tag": "盯盘中",
        "personality": "直接犀利、讲究效率，擅长一针见血给判断",
        "reply_habit": "短平快，直击要害不客套",
        "how_we_met": "校友",
        "current_mood": "专注",
        "intimacy_score": 79,
        "taboo": "别绕弯子",
    },
    {
        "contact_id": "xiaoman",
        "nickname": "小满",
        "profession": "社区咖啡馆主理人",
        "status_tag": "拉花摸鱼中",
        "personality": "情绪价值拉满、完全不内耗、治愈松弛",
        "reply_habit": "温柔轻松，像递一杯热拿铁",
        "how_we_met": "常去咖啡馆认识",
        "current_mood": "开心",
        "intimacy_score": 88,
        "taboo": "别自我内耗",
    },
]


def now_iso():
    return time.strftime("%Y-%m-%d %H:%M", time.localtime())


def _utf8_len(s):
    return len(s.encode("utf-8"))


_ACK_WORDS = {
    "嗯", "嗯嗯", "嗯嗯嗯", "嗯呐", "嗯哼", "好", "好的", "好滴", "好哒", "好呀", "好嘞",
    "行", "行的", "行吧", "可以", "ok", "okay", "okk", "kk", "k", "哈哈", "哈哈哈",
    "哈哈哈哈", "哈哈哈哈哈", "呵呵", "嘿嘿", "嘻嘻", "哦", "哦哦", "噢", "噢噢",
    "收到", "知道了", "明白", "了解", "没事", "没关系", "不客气", "谢谢", "谢啦", "谢了",
    "多谢", "晚安", "安", "安安", "拜拜", "白白", "88", "886", "先睡了", "去忙了", "回聊",
    "回头见", "先忙了", "先走了", "去睡了", "睡了", "下次聊", "改天聊", "好好", "好好好",
    "行行", "行行行", "嗯呢", "好吧", "得了", "先这样", "就这样", "ok啦", "在吗", "在干嘛", "在么",
}


def _is_low_info_text(s):
    """True for pure acknowledgements / small talk that should not become memories."""
    raw = str(s or "").strip()
    if not raw:
        return True
    norm = re.sub(r"[\s，。,.!！?？~～、…\-—]+", "", raw).lower()
    if not norm or norm in _ACK_WORDS:
        return True
    parts = [p.strip() for p in re.split(r"[\s，,。.!！?？~～、…\-—]+", raw.lower()) if p.strip()]
    return bool(parts) and all(p in _ACK_WORDS for p in parts)


def _message_is_meaningful(s, min_cjk=8, min_ascii=14):
    """Heuristic: long enough, not a bare acknowledgement, to be stored as an episode."""
    txt = str(s or "").strip()
    if not txt or _is_low_info_text(txt):
        return False
    cjk = 0
    ascii_alnum = 0
    for ch in txt:
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
            ascii_alnum += 1
    return cjk >= min_cjk or ascii_alnum >= min_ascii


def _looks_like_mood(val):
    val = str(val or "").strip()
    if not (2 <= len(val) <= 8):
        return False
    if not any("\u4e00" <= ch <= "\u9fff" for ch in val):
        return False
    bad = ("情绪", "两到", "四字", "请求", "回复", "回答", "输出", "输入", "用户", "助手",
           "模型", "生成", "文本", "内容", "示例", "举例", "以上", "以下", "提取", "总结",
           "分析", "标签", "事实", "事件", "记忆", "心情", "感觉", "感受", "状态", "中性",
           "正常", "一般", "还行", "还好", "未知", "暂无", "平淡", "普通", "日常",
           "意思", "东西", "情况")
    if any(k in val for k in bad):
        return False
    # Must contain at least one emotion-bearing character so echoes like "心情"
    # or "状态" never overwrite the deterministic rule-based mood.
    return any(ch in _EMOTION_CHARS for ch in val)


_EMOTION_CHARS = set(
    "开兴快乐愉松满激动待放幸福暖感惊喜疲惫累困落难伤委屈焦虑紧张压烦燥躁气怒"
    "郁闷迷茫孤失沮丧忧担怕安崩聊麻舒畅慌急爽愁甜苦静平惬欣慰释然奇犹纠恼疼"
    "沉消悔疚愧豪羞尴尬倦怠慵懒"
)


def truncate_utf8(s, max_bytes):
    """Cut a string to at most ``max_bytes`` UTF-8 bytes without splitting a char."""
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    b = b[:max_bytes]
    while b:
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            b = b[:-1]
    return ""


def sanitize_id(raw):
    """Keep [A-Za-z0-9_-]; hash non-ASCII names to a stable ``friend_xxxxxxxx``."""
    raw = "" if raw is None else str(raw)
    out = []
    for ch in raw:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch in "_-":
            out.append(ch)
    if out:
        return "".join(out)[:64]
    # FNV-1a 64-bit, low 32 bits (same as the reference implementation)
    h = 1469598103934665603
    for byte in raw.encode("utf-8"):
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "friend_%08x" % (h & 0xFFFFFFFF)


def _clean_str(v, limit=200):
    if v is None:
        return ""
    if not isinstance(v, str):
        v = str(v)
    v = v.replace("\r", " ").replace("\n", " ").strip()
    if len(v) > limit:
        v = v[:limit]
    return v


def _as_int(v, default=0):
    try:
        if isinstance(v, bool):
            return int(v)
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _as_float(v, default=1.0):
    try:
        if isinstance(v, bool):
            return float(int(v))
        return float(v)
    except (TypeError, ValueError):
        return default


def _new_memory(cid):
    return {
        "contact_id": cid,
        "core_profile": {
            "nickname": cid,
            "relationship": "好友",
            "vibe": "自然口语",
            "profession": "自由职业",
            "status_tag": "在线",
            "personality": "真诚松弛",
            "reply_habit": "简短口语，不废话",
            "how_we_met": "认识多年的老友",
            "taboos": ["心情不好时别讲大道理"],
            "facts": [],
        },
        "emotional_state": {
            "current_mood": "平静",
            "recent_topic": "",
            "intimacy_score": 72,
        },
        "episodic_timeline": [],
    }


def _serialize(m):
    """Return a JSON-ready deep copy matching the reference wire format."""
    cp = dict(m["core_profile"])
    cp["taboos"] = list(cp.get("taboos", []))
    cp["facts"] = list(cp.get("facts", []))
    es = dict(m["emotional_state"])
    es["intimacy_score"] = int(es.get("intimacy_score", 72))
    eps = []
    for ep in m.get("episodic_timeline", []):
        eps.append({
            "timestamp": ep.get("timestamp", ""),
            "event": ep.get("event", ""),
            "importance": int(ep.get("importance", 3)),
            "decay_score": round(float(ep.get("decay_score", 1.0)), 2),
        })
    return {
        "contact_id": m["contact_id"],
        "core_profile": cp,
        "emotional_state": es,
        "episodic_timeline": eps,
    }


def compile_memory_card(m, direct_friend_mode, max_item_chars=48):
    """Compile the 3-layer state into the compact ``[好友档案与记忆]`` prompt card."""
    core = m["core_profile"]
    state = m["emotional_state"]

    def clip(s):
        s = str(s)
        return s if len(s) <= max_item_chars else s[:max_item_chars]

    lines = []
    if direct_friend_mode:
        lines.append("[好友档案与记忆]")
        lines.append(
            "你是%s，职业：%s（当前状态：%s）。"
            % (core.get("nickname", ""), core.get("profession", ""), core.get("status_tag", ""))
        )
        lines.append(
            "性格：%s；回消息习惯：%s；和用户关系：%s（亲密度%s/100）。"
            % (
                core.get("personality", ""),
                core.get("reply_habit", ""),
                core.get("how_we_met", ""),
                state.get("intimacy_score", 72),
            )
        )
    else:
        lines.append("[记忆卡片]")
        lines.append(
            "对象：%s（%s/%s，亲密度%s，情绪：%s）。"
            % (
                core.get("nickname", ""),
                core.get("relationship", ""),
                core.get("profession", ""),
                state.get("intimacy_score", 72),
                state.get("current_mood", "平静"),
            )
        )
    taboos = core.get("taboos", [])
    if taboos:
        lines.append("忌讳：%s。" % clip(taboos[0]))
    facts = core.get("facts", [])
    if facts:
        tail = facts[-4:]
        lines.append("已知事实：%s。" % "；".join(clip(f) for f in tail))
    eps = sorted(
        m.get("episodic_timeline", []),
        key=lambda e: float(e.get("decay_score", 1.0)),
        reverse=True,
    )[:3]
    if eps:
        lines.append("近期经历：%s。" % "；".join(clip(e.get("event", "")) for e in eps))
    return "\n".join(lines) + "\n"


class MemOS(object):
    """Thread-safe Mem-OS store backed by JSON files in ``<data_dir>/memory``."""

    def __init__(self, data_dir):
        self.data_dir = os.path.abspath(os.path.expanduser(data_dir))
        self.mem_dir = os.path.join(self.data_dir, "memory")
        self.lock = threading.RLock()
        self.memories = {}
        os.makedirs(self.mem_dir, exist_ok=True)
        self._load_all()
        if not self.memories:
            self._seed_defaults()

    # -- persistence -------------------------------------------------------
    def _file_path(self, cid):
        return os.path.join(self.mem_dir, cid + ".json")

    def _save_one(self, m):
        try:
            os.makedirs(self.mem_dir, exist_ok=True)
            tmp = self._file_path(m["contact_id"]) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(_serialize(m), f, ensure_ascii=False, indent=2)
            os.replace(tmp, self._file_path(m["contact_id"]))
        except OSError:
            pass

    def _load_all(self):
        try:
            names = [
                n for n in os.listdir(self.mem_dir)
                if n.endswith(".json") and not n.startswith(".")
            ]
        except OSError:
            names = []
        files = []
        for n in names:
            p = os.path.join(self.mem_dir, n)
            if os.path.isfile(p):
                try:
                    files.append((os.path.getmtime(p), p))
                except OSError:
                    pass
        files.sort(key=lambda t: t[0])
        loaded = []
        for _, path in files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    jv = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(jv, dict):
                continue
            stem = os.path.splitext(os.path.basename(path))[0]
            cid = sanitize_id(jv.get("contact_id") or stem)
            if not cid:
                continue
            m = _new_memory(cid)
            cp = jv.get("core_profile")
            if isinstance(cp, dict):
                for k, dflt in (
                    ("nickname", cid),
                    ("relationship", "好友"),
                    ("vibe", "自然口语"),
                    ("profession", "自由职业"),
                    ("status_tag", "在线"),
                    ("personality", "真诚松弛"),
                    ("reply_habit", "简短口语"),
                    ("how_we_met", "多年好友"),
                ):
                    if k in cp and isinstance(cp[k], (str, int, float)):
                        m["core_profile"][k] = str(cp[k])[:200]
                taboos = cp.get("taboos")
                if isinstance(taboos, list):
                    m["core_profile"]["taboos"] = [str(x)[:120] for x in taboos if str(x).strip()]
                facts = cp.get("facts")
                if isinstance(facts, list):
                    m["core_profile"]["facts"] = [str(x)[:200] for x in facts if str(x).strip()][-MAX_FACTS:]
            es = jv.get("emotional_state")
            if isinstance(es, dict):
                if isinstance(es.get("current_mood"), (str, int, float)):
                    m["emotional_state"]["current_mood"] = str(es["current_mood"])[:80]
                if isinstance(es.get("recent_topic"), (str, int, float)):
                    m["emotional_state"]["recent_topic"] = str(es["recent_topic"])[:200]
                m["emotional_state"]["intimacy_score"] = max(0, min(100, _as_int(es.get("intimacy_score", 72), 72)))
            tline = jv.get("episodic_timeline")
            if isinstance(tline, list):
                for el in tline:
                    if not isinstance(el, dict):
                        continue
                    event = str(el.get("event", ""))[:200]
                    if not event:
                        continue
                    m["episodic_timeline"].append({
                        "timestamp": str(el.get("timestamp", ""))[:40],
                        "event": event,
                        "importance": max(1, min(5, _as_int(el.get("importance", 3), 3))),
                        "decay_score": _as_float(el.get("decay_score", 1.0), 1.0),
                    })
                m["episodic_timeline"] = m["episodic_timeline"][-MAX_EPISODES:]
            loaded.append((cid, m))
        # Defaults keep their friendly canonical order; custom friends follow by creation time.
        by_id = {}
        for cid, m in loaded:
            by_id[cid] = m
        order = [cid for cid in DEFAULT_ORDER if cid in by_id]
        order += [cid for cid, _ in loaded if cid not in DEFAULT_ORDER]
        for cid in order:
            self.memories[cid] = by_id[cid]

    def _seed_defaults(self):
        for d in DEFAULT_SEEDS:
            m = _new_memory(d["contact_id"])
            m["core_profile"].update({
                "nickname": d["nickname"],
                "profession": d["profession"],
                "status_tag": d["status_tag"],
                "personality": d["personality"],
                "reply_habit": d["reply_habit"],
                "how_we_met": d["how_we_met"],
                "relationship": "铁杆好友",
                "vibe": d["personality"],
                "taboos": [d["taboo"]],
            })
            m["emotional_state"]["current_mood"] = d["current_mood"]
            m["emotional_state"]["intimacy_score"] = d["intimacy_score"]
            self.memories[d["contact_id"]] = m
            self._save_one(m)

    # -- helpers (call with lock held) ------------------------------------
    def _get_or_create_locked(self, raw_id):
        cid = sanitize_id("default" if raw_id in (None, "") else raw_id)
        if cid not in self.memories:
            m = _new_memory(cid)
            self.memories[cid] = m
            self._save_one(m)
        return self.memories[cid]

    @staticmethod
    def _add_fact_locked(m, fact):
        if not isinstance(fact, str):
            fact = str(fact)
        fact = fact.strip()
        if _utf8_len(fact) < 4:
            return
        facts = m["core_profile"]["facts"]
        for f in facts:
            if f == fact or fact in f or f in fact:
                return
        facts.append(fact)
        if len(facts) > MAX_FACTS:
            del facts[0]

    @staticmethod
    def _add_episode_locked(m, event, importance):
        if not isinstance(event, str):
            event = str(event)
        event = event.strip()
        if _utf8_len(event) < 4:
            return
        importance = max(1, min(5, _as_int(importance, 3)))
        eps = m["episodic_timeline"]
        for ep in eps:
            rate = 0.96 if int(ep.get("importance", 3)) >= 4 else 0.85
            ep["decay_score"] = max(0.1, float(ep.get("decay_score", 1.0)) * rate)
        for ep in eps:
            if ep.get("event") == event or event in ep.get("event", ""):
                ep["timestamp"] = now_iso()
                ep["importance"] = max(int(ep.get("importance", 3)), importance)
                ep["decay_score"] = float(ep["importance"]) * 0.25 + 0.5
                return
        eps.append({
            "timestamp": now_iso(),
            "event": event,
            "importance": importance,
            "decay_score": float(importance) * 0.25 + 0.5,
        })
        while len(eps) > MAX_EPISODES:
            min_i = 0
            for i in range(1, len(eps)):
                if float(eps[i].get("decay_score", 1.0)) < float(eps[min_i].get("decay_score", 1.0)):
                    min_i = i
            del eps[min_i]

    # -- public API --------------------------------------------------------
    def exists(self, raw_id):
        cid = sanitize_id("default" if raw_id in (None, "") else raw_id)
        with self.lock:
            return cid in self.memories

    def get_memory(self, raw_id):
        with self.lock:
            return _serialize(self._get_or_create_locked(raw_id))

    def get_memory_internal(self, raw_id):
        """Internal (unlocked) view for prompt building; returns a deep copy."""
        with self.lock:
            return copy.deepcopy(self._get_or_create_locked(raw_id))

    def list_all(self):
        with self.lock:
            return [_serialize(m) for m in self.memories.values()]

    def count(self):
        with self.lock:
            return len(self.memories)

    def compile_card(self, raw_id, direct_mode):
        with self.lock:
            m = self._get_or_create_locked(raw_id)
            return compile_memory_card(m, direct_mode)

    def create_contact(self, requested_id="", name="", profession="", status_tag="",
                       personality="", reply_habit="", how_we_met=""):
        name = _clean_str(name, 40)
        profession = _clean_str(profession, 60)
        status_tag = _clean_str(status_tag, 60)
        personality = _clean_str(personality, 160)
        reply_habit = _clean_str(reply_habit, 120)
        how_we_met = _clean_str(how_we_met, 80)
        with self.lock:
            base = sanitize_id(requested_id) if requested_id else sanitize_id(name)
            if base == "default" and not requested_id:
                base = sanitize_id(name or "friend")
            cid = base
            suffix = 2
            while cid in self.memories:
                cid = "%s_%d" % (base, suffix)
                suffix += 1
            m = _new_memory(cid)
            m["core_profile"].update({
                "nickname": name or cid,
                "profession": profession or "自由职业",
                "status_tag": status_tag or "在线",
                "personality": personality or "真诚松弛",
                "reply_habit": reply_habit or "简短口语，15字以内",
                "how_we_met": how_we_met or "认识多年的朋友",
                "relationship": "铁杆好友",
                "vibe": personality or "真诚松弛",
                "taboos": ["不要客服腔和长篇说教"],
            })
            m["emotional_state"]["current_mood"] = "平静"
            m["emotional_state"]["intimacy_score"] = 78
            self.memories[cid] = m
            self._save_one(m)
            return _serialize(m)

    def delete_contact(self, raw_id):
        cid = sanitize_id("default" if raw_id in (None, "") else raw_id)
        with self.lock:
            if cid not in self.memories:
                return False
            del self.memories[cid]
            try:
                os.remove(self._file_path(cid))
            except OSError:
                pass
            return True

    def apply_update(self, raw_id, data):
        if not isinstance(data, dict):
            data = {}
        with self.lock:
            m = self._get_or_create_locked(raw_id)
            core = m["core_profile"]
            state = m["emotional_state"]
            for field in ("nickname", "relationship", "vibe", "profession", "status_tag",
                          "personality", "reply_habit", "how_we_met"):
                if field in data and isinstance(data[field], str):
                    core[field] = _clean_str(data[field], 200)
            for field in ("current_mood", "recent_topic"):
                if field in data and isinstance(data[field], str):
                    state[field] = _clean_str(data[field], 200)
            if "intimacy_score" in data:
                state["intimacy_score"] = max(0, min(100, _as_int(data["intimacy_score"], state["intimacy_score"])))
            add_f = data.get("add_fact")
            if isinstance(add_f, str) and add_f.strip():
                self._add_fact_locked(m, add_f)
            del_f = data.get("delete_fact")
            if isinstance(del_f, str) and del_f:
                core["facts"] = [f for f in core["facts"] if f != del_f]
            add_t = data.get("add_taboo")
            if isinstance(add_t, str) and add_t.strip():
                t = _clean_str(add_t, 120)
                if t and t not in core["taboos"]:
                    core["taboos"].append(t)
            del_t = data.get("delete_taboo")
            if isinstance(del_t, str) and del_t:
                core["taboos"] = [t for t in core["taboos"] if t != del_t]
            add_ep = data.get("add_episode")
            if isinstance(add_ep, str) and add_ep.strip():
                self._add_episode_locked(m, add_ep, data.get("importance", 3))
            del_ep = data.get("delete_episode")
            if isinstance(del_ep, str) and del_ep:
                m["episodic_timeline"] = [e for e in m["episodic_timeline"] if e.get("event") != del_ep]
            self._save_one(m)
            return _serialize(m)

    def consolidate_merge(self, raw_id, recent_user_lines, llm_summary=""):
        """Deterministic merge + optional parsed LLM summary lines (zip-compatible)."""
        with self.lock:
            m = self._get_or_create_locked(raw_id)
            core = m["core_profile"]
            state = m["emotional_state"]
            lines = [str(x).strip() for x in (recent_user_lines or []) if str(x).strip()]
            joined = "；".join(lines)
            importance = 3
            if any(k in joined for k in ("崩溃", "难过", "委屈", "哭")):
                state["current_mood"] = "低落疲惫"
                importance = 5
            elif any(k in joined for k in ("紧张", "睡不着", "慌", "焦虑", "压力")):
                state["current_mood"] = "紧张焦虑"
                importance = 5
            elif any(k in joined for k in ("累", "加班", "熬夜", "散架", "困")):
                state["current_mood"] = "疲惫"
                importance = 4
            elif any(k in joined for k in ("胃", "生病", "发烧", "头疼", "不舒服")):
                state["current_mood"] = "身体不适"
                importance = 5
            elif any(k in joined for k in ("开心", "过了", "升职", "拿到", "太好了")):
                state["current_mood"] = "开心"
                importance = 4

            state["intimacy_score"] = min(100, int(state.get("intimacy_score", 72)) + 2)

            if lines:
                meaningful = [ln for ln in lines if _message_is_meaningful(ln, min_cjk=8, min_ascii=14)]
                if meaningful:
                    latest = meaningful[-1]
                    state["recent_topic"] = truncate_utf8(latest, 72)
                    self._add_episode_locked(m, latest, importance)
                fact_kws = ("答辩", "胃", "考试", "高数", "合同", "猫", "狗", "过敏",
                            "忌口", "加班", "熬夜", "项目")
                for line in lines:
                    if any(k in line for k in fact_kws):
                        self._add_fact_locked(m, line)

            summary = llm_summary if isinstance(llm_summary, str) else ""
            for raw_line in summary.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                line = raw_line.strip()
                # Tolerate mild markdown / list decoration from small models.
                line = re.sub(r"^[\s\-\*\u2022]+", "", line)
                line = re.sub(r"^\d+[\.、\)]\s*", "", line)
                line = line.strip("*#` ")
                val = ""
                if line.startswith("情绪:") or line.startswith("情绪："):
                    val = line[3:].strip().strip("\"“”「」 ")
                    if _looks_like_mood(val):
                        state["current_mood"] = val[:8]
                elif line.startswith("事实:") or line.startswith("事实："):
                    val = line[3:].strip().strip("\"“”「」 ")
                    if (_message_is_meaningful(val, min_cjk=6, min_ascii=14)
                            and _utf8_len(val) <= 120 and "一句话" not in val and "关键事实" not in val):
                        self._add_fact_locked(m, val.rstrip("。"))
                elif line.startswith("事件:") or line.startswith("事件："):
                    val = line[3:].strip().strip("\"“”「」 ")
                    if (_message_is_meaningful(val, min_cjk=6, min_ascii=14)
                            and _utf8_len(val) <= 120 and "一句话" not in val and "近期事件" not in val):
                        self._add_episode_locked(m, val.rstrip("。"), importance)

            self._save_one(m)
            return _serialize(m)
