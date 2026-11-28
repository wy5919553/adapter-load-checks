# -*- coding: utf-8 -*-
"""stability.py — 同一组权重、不同合并算子，读数差多少；这一格能不能当结论引用。

只读已有的评测结果 JSON，不加载模型。原型，先只验证「算子不变性」这一项检查
（判分口径、作答方式、题集重叠、模板占位那四项由 evallint 提供，后面并进同一张表）。

分组：按 (dataset, 权重, 算子名)。peftmat 的剂量从 tag 的 -dNNN 里取，各算各的。
判据：同一组权重下，各算子均值的极差 > max(5.0, 2×组内 sd) → 这个点不能报点，只能报区间。

用法：
    python stability.py evals/ --dataset reason_sys_v6 --weights 0.82,0.18
    python stability.py evals/ --json report.json
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def op_name(combo, tag):
    """算子名。物化的 peftmat 按剂量分开，拼秩的 linfix 算正路。"""
    combo = combo or "?"
    m = re.search(r"-d(\d{3})-", tag or "")
    if combo == "peftmat":
        return "peftmat-s%.2f" % (int(m.group(1)) / 100 if m else 1.0)
    return combo


def load(files):
    rows = []
    for p in files:
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if not j.get("acc") or j.get("step_rate") is None:
            continue
        rows.append({
            "file": os.path.basename(p),
            "dataset": j.get("dataset") or "",
            "weights": ",".join("%.2f" % x for x in (j.get("weights") or [])),
            "op": op_name(j.get("combo"), j.get("tag")),
            "combo": j.get("combo") or "",
            "acc": j["acc"] * 100,
            "n": j.get("n") or 0,
            "step": j["step_rate"],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--min-n", type=int, default=60)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    rows = [r for r in load(glob.glob(os.path.join(a.dir, "eval-*.json"))) if r["n"] >= a.min_n]
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    if a.weights:
        rows = [r for r in rows if r["weights"] == a.weights]

    cells = defaultdict(list)   # (dataset, weights, op) -> cells
    for r in rows:
        cells[(r["dataset"], r["weights"], r["op"])].append(r)

    report = []
    print("%-14s %-11s %-16s %5s %6s %6s %6s  %s"
          % ("dataset", "weights", "operator", "n", "acc", "sd", "step", "quotable"))
    by_point = defaultdict(list)
    for (ds, w, op), cs in sorted(cells.items()):
        accs = [c["acc"] for c in cs]
        sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
        by_point[(ds, w)].append({"op": op, "n": len(cs),
                                  "acc": statistics.mean(accs), "sd": sd,
                                  "step": statistics.mean([c["step"] for c in cs])})
    for (ds, w), ops in sorted(by_point.items()):
        means = [o["acc"] for o in ops]
        spread = max(means) - min(means) if len(means) > 1 else 0.0
        worst_sd = max(o["sd"] for o in ops)
        # 保守判据：所有算子内部都紧（sd<=2）且互相之间也紧（极差<=5）才算可报点
        quotable = ("unknown" if len(ops) < 2 else
                    "number" if (spread <= 5.0 and worst_sd <= 2.0) else "interval")
        thr = 5.0
        for o in ops:
            print("%-14s %-11s %-16s %5d %6.1f %6.1f %6.2f  %s"
                  % (ds, w, o["op"], o["n"], o["acc"], o["sd"], o["step"], quotable))
        report.append({"dataset": ds, "weights": w, "spread": round(spread, 1),
                       "threshold": round(thr, 1), "quotable": quotable,
                       "operators": {o["op"]: {"n_cells": o["n"], "acc": round(o["acc"], 1),
                                               "sd": round(o["sd"], 1),
                                               "step": round(o["step"], 2)} for o in ops},
                       "note": ("同权重不同算子读数相差 %.1f 点（最松的算子 sd=%.1f）"
                                % (spread, worst_sd)) if quotable == "interval" else ""})
    if a.json:
        json.dump(report, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\nwrote %s（%d 个权重点）" % (a.json, len(report)))


if __name__ == "__main__":
    main()
