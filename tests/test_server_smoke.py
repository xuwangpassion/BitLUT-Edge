"""Smoke test for the local HTTP server and Friends Circle API (stdlib only).

Starts app/server.py on an ephemeral port with a temporary data directory, so
it never touches the user's real friend memories. No model inference is
required for these endpoints.
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct", "tokenizer.json")
SERVER = os.path.join(ROOT, "app", "server.py")


def http_json(base, method, path, payload=None, origin=None, timeout=10):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if origin is not None:
        headers["Origin"] = origin
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, (json.loads(body) if body.startswith(("{", "[")) else body)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, body


class ServerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(TOKENIZER):
            raise unittest.SkipTest("tokenizer.json not found: %s" % TOKENIZER)
        cls.tmp = tempfile.mkdtemp(prefix="bitlut-server-test-")
        data_dir = os.path.join(cls.tmp, "data")
        models_dir = os.path.join(cls.tmp, "models")
        os.makedirs(models_dir, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        cls.proc = subprocess.Popen(
            [
                sys.executable, "-B", "-u", SERVER,
                "--no-open", "--host", "127.0.0.1", "--port", "0", "--port-tries", "1",
                "--cli", os.path.join(ROOT, "bitlut_cli"),
                "--tokenizer", TOKENIZER,
                "--html", os.path.join(ROOT, "app", "index.html"),
                "--models-dir", models_dir,
                "--install-dir", models_dir,
                "--data-dir", data_dir,
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        cls.lines = []
        cls.q = queue.Queue()

        def reader():
            for line in cls.proc.stdout:
                cls.lines.append(line.rstrip("\n"))
                cls.q.put(line)

        cls.reader = threading.Thread(target=reader, daemon=True)
        cls.reader.start()

        deadline = time.time() + 25
        port = None
        pattern = re.compile(r"http://127\.0\.0\.1:(\d+)/")
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                break
            try:
                line = cls.q.get(timeout=0.3)
            except queue.Empty:
                continue
            m = pattern.search(line)
            if m and "已启动" in line:
                port = int(m.group(1))
                break
        if not port:
            cls.tearDownClass()
            raise RuntimeError("server failed to start:\n" + "\n".join(cls.lines[-30:]))
        cls.port = port
        cls.base = "http://127.0.0.1:%d" % port

    @classmethod
    def tearDownClass(cls):
        proc = getattr(cls, "proc", None)
        if proc is not None:
            if proc.poll() is None:
                try:
                    http_json(cls.base, "POST", "/api/shutdown", {}, origin=cls.base, timeout=5)
                    proc.wait(timeout=5)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
            try:
                proc.stdout.close()
            except Exception:
                pass
        tmp = getattr(cls, "tmp", None)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_health_and_index(self):
        status, data = http_json(self.base, "GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data.get("app"), "bitlut")
        self.assertEqual(data.get("version"), "4.1")
        self.assertIn("models", data)
        self.assertIn("0.5b", data["models"])
        self.assertIn("1.5b", data["models"])

        with urllib.request.urlopen(self.base + "/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn("BitLUT-Edge v4.1", html)
        # Default panels must stay collapsed on first load.
        self.assertIn('<section class="settings-bar hidden" id="settingsBar">', html)
        self.assertIn('class="wizard-card hidden" id="wizardCard"', html)

    def test_friends_api_crud_and_origin_guard(self):
        status, data = http_json(self.base, "GET", "/v1/contacts")
        self.assertEqual(status, 200)
        self.assertEqual(len(data["contacts"]), 5)
        self.assertEqual({c["contact_id"] for c in data["contacts"]},
                         {"laochen", "linxia", "zhouyisheng", "aze", "xiaoman"})

        # Same-origin POST creates a temporary friend.
        status, created = http_json(self.base, "POST", "/v1/contact/create",
                                    {"name": "烟测好友", "profession": "测试工程师"},
                                    origin=self.base)
        self.assertEqual(status, 200)
        cid = created["contact_id"]
        self.addCleanup(self._delete_contact, cid)
        self.assertEqual(created["core_profile"]["profession"], "测试工程师")

        status, mem = http_json(self.base, "GET", "/v1/memory?contact_id=" + cid)
        self.assertEqual(status, 200)
        self.assertEqual(mem["contact_id"], cid)

        status, updated = http_json(self.base, "POST", "/v1/memory/update",
                                    {"contact_id": cid, "add_fact": "烟测事实：喜欢猫"},
                                    origin=self.base)
        self.assertEqual(status, 200)
        self.assertIn("烟测事实：喜欢猫", updated["core_profile"]["facts"])

        # Cross-origin or missing Origin is rejected.
        status, err = http_json(self.base, "POST", "/v1/contact/create",
                                {"name": "bad"}, origin="http://evil.example")
        self.assertEqual(status, 403)
        self.assertIn("forbidden", err.get("error", ""))

        status, deleted = http_json(self.base, "POST", "/v1/contact/delete",
                                    {"contact_id": cid}, origin=self.base)
        self.assertEqual(status, 200)
        self.assertTrue(deleted.get("deleted"))

    def _delete_contact(self, cid):
        try:
            http_json(self.base, "POST", "/v1/contact/delete", {"contact_id": cid},
                      origin=self.base, timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    unittest.main()
