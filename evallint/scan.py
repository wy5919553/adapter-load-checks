# -*- coding: utf-8 -*-
"""批量体检：把一个目录、一组文件或通配符里的评测输出全扫一遍。

单文件 `check` 只能回答"这一份有没有问题"；改完判据以后要回答的是
"全量里多少 ok / 多少 bad、改动前后变了没有"。这件事以前是现写脚本干的
（_survey.py），脚本不进包、数字对不上就没人知道跑的是哪一版；现在收进 CLI，
判据和统计出自同一份代码。

和 check 的关系：扫描就是"对每个文件各跑一次 check，再汇总"，
所以单个文件的判定逻辑不在这里，也不许在这里另写一套。
"""
from __future__ import annotations

import glob
import os
from collections import Counter

from .core import load_records, report

_WILD = ("*", "?", "[")


def collect(paths, pattern="*.json", recursive=False):
    """把参数展开成文件列表：目录按 pattern 取，通配符直接展开，其余当文件。

    去重按绝对路径，排序按文件名——两次扫描的顺序必须一样，否则前后对比时
    "第 3 个文件"这种说法会漂。
    """
    files = []
    for p in paths:
        if os.path.isdir(p):
            pat = os.path.join(p, "**", pattern) if recursive else os.path.join(p, pattern)
            files.extend(glob.glob(pat, recursive=recursive))
        elif any(ch in p for ch in _WILD):
            files.extend(glob.glob(p, recursive=True))
        else:
            files.append(p)
    seen = set()
    out = []
    for f in sorted(files, key=lambda x: os.path.basename(x)):
        key = os.path.abspath(f)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def scan_files(files, train_texts=None, thr=None):
    """逐文件跑 report，收集判定与一句说明；读不了/空文件单列，不混进分布。"""
    rows, errors = [], []
    for f in files:
        try:
            if os.path.getsize(f) == 0:
                # 先判零字节：空 json 会被 json 解析成 JSONDecodeError，那句报错看不懂
                errors.append({"path": f, "error": "空文件（没有记录）"})
                continue
            recs = load_records(f)
        except OSError as e:
            errors.append({"path": f, "error": "读不了：%s" % e})
            continue
        except Exception as e:                      # noqa: BLE001
            errors.append({"path": f, "error": "%s: %s" % (type(e).__name__, e)})
            continue
        if not recs:
            # 空文件不是"三项都过"，是没有东西可查——和 check 的返回码保持一致
            errors.append({"path": f, "error": "空文件（没有记录）"})
            continue
        rep = report(recs, train_texts or [], path=f, thr=thr)
        v = rep["verdict"]
        nm = rep["scoring"].get("answer_line_nearmiss", 0)
        mg = (rep["scoring"].get("misgrade") or {}).get("n", 0)
        note = (v.get("tpl_note") or v.get("scoring_note") or v.get("contam_note")
                or v.get("fid_note") or "")
        if not note:
            # 判定是 ok/info 时也把"差一个字的答案行""疑似漏读"带上，否则数字低了没理由
            bits = []
            if nm:
                bits.append("另 %d 条写成「答案是」/「答：」" % nm)
            if mg:
                bits.append("%d 条疑似判分器漏读（竖式/代码块）" % mg)
            note = "；".join(bits)
        rows.append({
            "path": f,
            "name": os.path.basename(f),
            "n": len(recs),
            "worst": v["worst"],
            "scoring": v["scoring"],
            "tpl": v.get("tpl", "ok"),
            "mode": v["mode"],
            "contam": v["contam"],
            "fid": v["fid"],
            "gap": rep["scoring"].get("gap_points"),
            "near": nm,
            "misgrade": mg,
            "note": note,
        })
    return rows, errors


def distribute(rows):
    """总判定与四项各自的分布。"""
    dist = Counter(r["worst"] for r in rows)
    cols = {k: Counter(r[k] for r in rows)
            for k in ("scoring", "tpl", "mode", "contam", "fid")}
    return dict(dist), {k: dict(v) for k, v in cols.items()}


_ORDER = {"bad": 0, "warn": 1, "ok": 2, "info": 3, "na": 4}
_CN = {"scoring": "判分", "tpl": "模板", "mode": "模式", "contam": "污染", "fid": "保真"}
_FLAG = {"ok": "[ok]", "warn": "[!!]", "bad": "[xx]"}


def _cn_dist(d, keys):
    return " / ".join("%s %d" % (k, d.get(k, 0)) for k in keys if d.get(k))


def print_scan(rows, errors, pattern="", show_all=False, top=20):
    print("扫描 %d 个文件%s" % (len(rows), ("（%s）" % pattern) if pattern else ""))
    if errors:
        print("读不了 %d 个（不计入分布）：" % len(errors))
        for e in errors:
            print("  [--] %s  %s" % (os.path.basename(e["path"]), e["error"]))
    if not rows:
        return
    dist, cols = distribute(rows)
    print("总判定：%s" % _cn_dist(dist, ("ok", "warn", "bad")))
    for k in ("scoring", "tpl", "mode", "contam", "fid"):
        print("  %s：%s" % (_CN[k], _cn_dist(cols[k], ("ok", "warn", "bad", "info", "na"))))
    problems = sorted([r for r in rows if r["worst"] != "ok"],
                      key=lambda r: (_ORDER.get(r["worst"], 9), -(r["gap"] or 0), r["name"]))
    listed = rows if show_all else problems[:top]
    if listed:
        print("")
        print("%s：" % ("全部" if show_all else "有问题的"))
        for r in listed:
            gap = "n/a" if r["gap"] is None else ("%.1f 点" % r["gap"])
            keys = ["scoring"] + (["tpl"] if r.get("tpl") not in (None, "ok") else []) \
                + ["contam", "fid"]
            print("%s %-44s %s 差 %s  %s"
                  % (_FLAG.get(r["worst"], "[??]"), r["name"][:44],
                     " ".join("%s=%s" % (_CN[k], r[k]) for k in keys),
                     gap, r["note"][:60]))
    hidden = len(rows) - len(listed)
    if hidden > 0:
        print("...另有 %d 个文件未列出（有问题的共 %d 个，--all 看全部）"
              % (hidden, len(problems)))


def scan(paths, train_texts=None, pattern="*.json", recursive=False, thr=None):
    files = collect(paths, pattern=pattern, recursive=recursive)
    rows, errors = scan_files(files, train_texts, thr=thr)
    dist, cols = distribute(rows)
    return {"n_files": len(files), "rows": rows, "errors": errors,
            "dist": dist, "columns": cols}
