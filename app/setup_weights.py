#!/usr/bin/env python3
"""Auto-discover, extract, merge, and SHA256-verify BitLUT-Edge weight files.

Users can simply leave downloaded split zips or .blut files inside the app
folder, exports/, or the system Downloads / Desktop folder and click
"一键扫描并自动安装权重" in the UI (POST /api/setup) or run this script.

Pure Python standard library, no third-party dependencies.
"""
import hashlib
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

SPECS = [
    {
        "label": "0.5B",
        "target": "qwen2.5_0.5b_bitlut_v3.blut",
        "part_glob": "qwen2.5_0.5b_bitlut_v3_part*of*.zip",
        "part_re": re.compile(r"qwen2\.5_0\.5b_bitlut_v3_part(\d+)of(\d+)\.zip$", re.I),
        # Official release build + the locally exported v3 weights shipped with this app.
        "sha256": [
            "5a5dda898f84179c15056c76825dcb804908319a1bef9609da2d915083eb8488",
            "b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f",
        ],
    },
    {
        "label": "1.5B",
        "target": "qwen2.5_1.5b_bitlut_v4.blut",
        "part_glob": "qwen2.5_1.5b_bitlut_v4_part*of*.zip",
        "part_re": re.compile(r"qwen2\.5_1\.5b_bitlut_v4_part(\d+)of(\d+)\.zip$", re.I),
        # Official release build + the locally re-exported v4 weights shipped with this app.
        "sha256": [
            "e9ba3b8b9b000515cd58213c9a04bf417f2b48ac288f1b060bf21c20c5704d45",
            "f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709",
        ],
    },
]


def _dedup_dirs(dirs):
    seen = set()
    unique = []
    for d in dirs:
        try:
            p = Path(d).expanduser().resolve()
        except OSError:
            continue
        if p in seen:
            continue
        seen.add(p)
        unique.append(Path(d).expanduser())
    return unique


def default_search_dirs(install_dir):
    """Directories scanned by the setup wizard (in order)."""
    home = Path.home()
    dirs = [
        Path(install_dir),
        Path(install_dir) / "exports",
        ROOT / "exports",
        ROOT,
        ROOT.parent,
    ]
    for name in ("Downloads", "下载", "Desktop", "桌面"):
        p = home / name
        if p.exists() and p.is_dir():
            dirs.append(p)
    return _dedup_dirs(dirs)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_valid_weight(path, min_mb=10):
    try:
        return path.is_file() and path.stat().st_size > min_mb * 1024 * 1024
    except OSError:
        return False


def find_direct_blut(spec, dirs):
    for d in dirs:
        cand = Path(d) / spec["target"]
        if _is_valid_weight(cand):
            return cand
    return None


def find_split_zips(spec, dirs):
    for d in dirs:
        matches = {}
        expected_total = None
        try:
            entries = list(Path(d).glob(spec["part_glob"]))
        except OSError:
            continue
        for p in entries:
            m = spec["part_re"].search(p.name)
            if not m:
                continue
            idx, total = int(m.group(1)), int(m.group(2))
            if expected_total is None:
                expected_total = total
            if total == expected_total:
                matches[idx] = p
        if expected_total and len(matches) == expected_total:
            return [matches[i] for i in range(1, expected_total + 1)]
    return None


def merge_from_zips(spec, parts, dst, log=print):
    log("[BitLUT-Edge] 发现 %s 的 %d 个分卷，开始合并…" % (spec["label"], len(parts)))
    tmp_dst = dst.with_name(dst.name + ".tmp")
    try:
        with open(tmp_dst, "wb") as out:
            for zp in parts:
                log("  - 解出 %s …" % zp.name)
                with zipfile.ZipFile(zp, "r") as zf:
                    names = [n for n in zf.namelist() if not n.endswith("/")]
                    if not names:
                        raise RuntimeError("空压缩包: %s" % zp.name)
                    with zf.open(names[0], "r") as src:
                        shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
        digest = sha256_file(tmp_dst)
        if digest not in spec["sha256"]:
            log("[BitLUT-Edge] 校验失败：%s SHA256 不匹配（%s…），已丢弃。" % (spec["label"], digest[:12]))
            tmp_dst.unlink()
            return False
        os.replace(tmp_dst, dst)
        log("[BitLUT-Edge] %s 安装完成（%.1f MiB，SHA256 校验通过）。" % (
            spec["label"], dst.stat().st_size / (1024 * 1024)))
        return True
    except Exception as e:  # noqa: BLE001 - report any unzip/IO error to the UI log
        log("[BitLUT-Edge] 合并 %s 失败：%s" % (spec["label"], e))
        try:
            tmp_dst.unlink()
        except OSError:
            pass
        return False


def run_setup(install_dirs, search_dirs=None, model_dirs=None, log=print):
    """Scan and install missing weights into install_dirs[0].

    Returns a list of model labels that are available afterwards.
    """
    install_dirs = [Path(d) for d in install_dirs]
    primary = install_dirs[0]
    model_dirs = [Path(d) for d in (model_dirs or [])]
    if search_dirs is None:
        search_dirs = default_search_dirs(primary)
    search_dirs = list(_dedup_dirs(list(search_dirs)))
    check_dirs = _dedup_dirs(install_dirs + model_dirs)

    try:
        primary.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log("[BitLUT-Edge] 无法创建模型目录 %s：%s" % (primary, e))

    ready = []
    for spec in SPECS:
        label = spec["label"]
        existing = find_direct_blut(spec, check_dirs)
        if existing is not None:
            log("[%s] 已就绪：%s" % (label, existing))
            ready.append(label)
            continue

        found = find_direct_blut(spec, search_dirs)
        if found is not None:
            dst = primary / spec["target"]
            try:
                if found.resolve() != dst.resolve():
                    log("[%s] 在 %s 发现模型，复制到 %s …" % (label, found, dst))
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".tmp")
                    shutil.copy2(found, tmp)
                    os.replace(tmp, dst)
                log("[%s] 安装完成：%s" % (label, dst))
                ready.append(label)
            except OSError as e:
                log("[%s] 复制失败：%s" % (label, e))
            continue

        parts = find_split_zips(spec, search_dirs)
        if parts:
            dst = primary / spec["target"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if merge_from_zips(spec, parts, dst, log=log):
                ready.append(label)
            continue

        log("[%s] 未找到权重或分卷（需要 %s，可下载后放入 Downloads 再点一键安装）。" % (label, spec["target"]))

    if ready:
        log("[BitLUT-Edge] 当前可用模型：%s" % "、".join(ready))
    else:
        log("[BitLUT-Edge] 还没有可用的模型权重。")
    return ready


def main():
    install = ROOT / "exports"
    model_dirs = [ROOT / "exports", ROOT]
    lines = []
    run_setup([install], default_search_dirs(install), model_dirs=model_dirs, log=lines.append)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
