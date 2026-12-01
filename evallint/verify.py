# -*- coding: utf-8 -*-
"""改判据之后，一次把该跑的都跑完。

用法：
    python verify.py            # 全跑，跟 golden.json 比；不一致返回 1
    python verify.py --update   # 认可当前结果，写回 golden.json
    python verify.py --fast     # 跳过两次全量扫描（只跑自测和探针）

判据是有意会变的：改完跑一遍，数字不对就看是"改歪了"还是"本来该变"，
后者用 --update 认下来，README 里的表也顺手改。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden.json")
EVAL_GLOB = "../eval-*.json"
SCAN_EXPECTED_KEYS = ("dist", "columns")


def run(cmd, timeout=600):
    """跑一个脚本，返回 (返回码, stdout)。自带 PYTHONIOENCODING，免得中文乱码。"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable] + cmd, cwd=HERE, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env,
                       timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def step_selftest():
    code, out = run(["selftest.py"])
    ok = code == 0 and "全部通过" in out
    n = out.count("[ok]")
    return ok, "22 组 %d 条断言，返回码 %d" % (n, code)


def step_audit():
    code, out = run(["audit.py"])
    ok = code == 0 and "不合格 0" in out
    line = [l for l in out.splitlines() if "不合格" in l]
    return ok, (line[-1].strip() if line else out.strip()[-60:])


def step_adversarial():
    code, out = run(["_adv_tpl.py"])
    ok = "漏抓 0 条" in out and "误抓 0 条" in out
    miss = [l for l in out.splitlines() if l.startswith("漏抓")]
    fp = [l for l in out.splitlines() if l.startswith("误抓")]
    return ok, "；".join(miss + fp)


def step_fuzz():
    code, out = run(["_fuzz_tpl.py"])
    ok = "100.0%" in out and "没有错的" in out
    lines = [l for l in out.splitlines() if "对（" in l or "没有错" in l]
    return ok, " / ".join(l.strip() for l in lines)


def step_echo_cross():
    code, out = run(["_probe_echo.py"])
    ok = code == 0 and "老规则命中" in out
    first = [l for l in out.splitlines() if "老规则命中" in l]
    return ok, (first[0].strip() if first else "没输出")


def step_robust():
    code, out = run(["_probe_robust.py"])
    ok = code == 0 and "崩了" not in out
    n = len([l for l in out.splitlines() if "条数" in l])
    return ok, "%d 组异常输入，无崩溃" % n


def step_prefix_boundary():
    code, out = run(["_probe_prefix.py"])
    ok = code == 0 and "档位会变的文件" in out
    first = [l for l in out.splitlines() if "档位会变的文件" in l]
    return ok, (first[0].strip() if first else "没输出")


def scan_once(tmp_name="_verify_scan.json"):
    """全量扫一遍，返回解析后的 JSON 和耗时。"""
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "run.py", "scan", EVAL_GLOB, "--json"],
                       cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=600)
    data = json.loads(p.stdout)
    return data, time.time() - t0


def main(argv):
    update = "--update" in argv
    fast = "--fast" in argv
    results = []

    for name, fn in (("selftest", step_selftest), ("audit", step_audit),
                     ("对抗集", step_adversarial), ("模糊测试", step_fuzz),
                     ("旧规则对账", step_echo_cross), ("鲁棒性", step_robust),
                     ("占位符+数字边界", step_prefix_boundary)):
        t0 = time.time()
        try:
            ok, detail = fn()
        except Exception as e:                     # noqa: BLE001
            ok, detail = False, "%s: %s" % (type(e).__name__, e)
        results.append((name, ok, detail, time.time() - t0))

    scan = None
    if not fast:
        try:
            a, ta = scan_once()
            b, tb = scan_once()
            same = a == b
            scan = {"dist": a["dist"], "columns": a["columns"],
                    "n_files": a["n_files"]}
            results.append(("全量扫描", True,
                            "%d 份 %.1fs：ok %d / warn %d / bad %d"
                            % (a["n_files"], ta, a["dist"].get("ok", 0),
                               a["dist"].get("warn", 0), a["dist"].get("bad", 0)),
                            ta))
            results.append(("两次结果一致", same, "逐字段相同" if same else "不一致", 0.0))
        except Exception as e:                     # noqa: BLE001
            results.append(("全量扫描", False, "%s: %s" % (type(e).__name__, e), 0.0))

    print("== 体检结果 ==")
    for name, ok, detail, dt in results:
        print("  %-14s %s  %-46s %5.1fs" % (name, "[ok]" if ok else "[xx]", detail, dt))

    fail = [r for r in results if not r[1]]
    if scan is not None:
        old = {}
        if os.path.exists(GOLDEN):
            # utf-8-sig：这个文件可能被 PowerShell 的 Out-File/Set-Content 写进 BOM
            with open(GOLDEN, encoding="utf-8-sig") as f:
                old = json.load(f)
        if update:
            with open(GOLDEN, "w", encoding="utf-8") as f:
                json.dump(scan, f, ensure_ascii=False, indent=2)
            print("\n已写回 golden.json")
        elif old:
            diff = []
            for k in SCAN_EXPECTED_KEYS:
                if old.get(k) != scan.get(k):
                    diff.append("  %s 变了：%s -> %s" % (k, old.get(k), scan.get(k)))
            if diff:
                fail.append(("golden", False, "数字跟 golden.json 不一致", 0.0))
                print("\n跟上次认下来的数字不一致：")
                print("\n".join(diff))
                print("确认是「判据本该变」就跑 --update，否则查为什么变了。")
            else:
                print("\n数字跟 golden.json 一致")
        else:
            print("\n还没有 golden.json，跑一次 --update 把它认下来")

    print("\n%s" % ("全部通过" if not fail else "有 %d 项没过" % len(fail)))
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
