"""Unit tests for the Mem-OS three-layer memory store (stdlib only)."""
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

import mem_os  # noqa: E402


class MoodAndGateTests(unittest.TestCase):
    def test_looks_like_mood_rejects_placeholders(self):
        for bad in ("心情", "状态", "中性", "正常", "一般", "还行", "未知", "暂无", "情绪", ""):
            self.assertFalse(mem_os._looks_like_mood(bad), bad)
        for good in ("疲惫", "开心", "紧张焦虑", "低落", "平静", "委屈"):
            self.assertTrue(mem_os._looks_like_mood(good), good)

    def test_low_info_gate(self):
        for text in ("嗯", "哈哈", "ok", "OK!", "好的", "在吗", "先睡了", "  "):
            self.assertTrue(mem_os._is_low_info_text(text), text)
        for text in ("我最近加班到十点，快散架了", "周末去爬山吗？", "帮我看看这个 bug"):
            self.assertFalse(mem_os._is_low_info_text(text), text)

    def test_meaningful_message(self):
        self.assertFalse(mem_os._message_is_meaningful("嗯嗯"))
        self.assertFalse(mem_os._message_is_meaningful("哈哈"))
        self.assertTrue(mem_os._message_is_meaningful("最近连着熬了三天大夜，快散架了"))
        self.assertTrue(mem_os._message_is_meaningful("release checklist ready for review"))


class MemOSStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bitlut-memos-test-")
        self.mem = mem_os.MemOS(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_default_seeds_are_persisted(self):
        self.assertEqual(self.mem.count(), 5)
        for cid in mem_os.DEFAULT_ORDER:
            self.assertTrue(self.mem.exists(cid), cid)
            self.assertTrue(os.path.isfile(os.path.join(self.tmp, "memory", cid + ".json")))
        self.assertEqual(sorted(os.listdir(os.path.join(self.tmp, "memory"))),
                         sorted(cid + ".json" for cid in mem_os.DEFAULT_ORDER))

    def test_create_reload_and_delete_contact(self):
        created = self.mem.create_contact(name="测试好友", profession="产品经理")
        cid = created["contact_id"]
        self.assertNotIn(cid, mem_os.DEFAULT_ORDER)
        self.assertEqual(created["core_profile"]["nickname"], "测试好友")
        self.assertEqual(created["core_profile"]["profession"], "产品经理")

        # Re-opening the same data dir must see the new contact.
        reopened = mem_os.MemOS(self.tmp)
        self.assertTrue(reopened.exists(cid))
        self.assertEqual(reopened.count(), 6)

        self.assertTrue(reopened.delete_contact(cid))
        self.assertFalse(reopened.exists(cid))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "memory", cid + ".json")))
        self.assertFalse(self.mem.delete_contact("does-not-exist"))

    def test_apply_update_adds_and_deletes_fields(self):
        cid = self.mem.create_contact(name="更新测试", profession="设计师")["contact_id"]
        self.mem.apply_update(cid, {
            "add_fact": "对海鲜过敏",
            "add_taboo": "不要催婚",
            "add_episode": "一起去看过演唱会",
            "intimacy_score": 120,
        })
        mem = self.mem.get_memory(cid)
        self.assertIn("对海鲜过敏", mem["core_profile"]["facts"])
        self.assertIn("不要催婚", mem["core_profile"]["taboos"])
        self.assertEqual(len(mem["episodic_timeline"]), 1)
        self.assertEqual(mem["emotional_state"]["intimacy_score"], 100)

        self.mem.apply_update(cid, {
            "delete_fact": "对海鲜过敏",
            "delete_taboo": "不要催婚",
            "delete_episode": "一起去看过演唱会",
        })
        mem = self.mem.get_memory(cid)
        self.assertNotIn("对海鲜过敏", mem["core_profile"]["facts"])
        self.assertNotIn("不要催婚", mem["core_profile"]["taboos"])
        self.assertEqual(mem["episodic_timeline"], [])

    def test_consolidate_rule_mood_not_overwritten_by_placeholder(self):
        cid = self.mem.create_contact(name="整理测试", profession="程序员")["contact_id"]
        before = self.mem.get_memory(cid)["emotional_state"]["intimacy_score"]
        self.mem.consolidate_merge(
            cid,
            ["最近连着熬了三天大夜，快散架了"],
            "情绪:心情\n情绪:疲惫\n事实:正在赶一个重要项目\n事件:连续三天熬夜赶工",
        )
        mem = self.mem.get_memory(cid)
        self.assertEqual(mem["emotional_state"]["current_mood"], "疲惫")
        self.assertGreater(mem["emotional_state"]["intimacy_score"], before)
        self.assertTrue(mem["episodic_timeline"])
        self.assertIn("最近连着熬了三天大夜，快散架了", mem["emotional_state"]["recent_topic"])


if __name__ == "__main__":
    unittest.main()
