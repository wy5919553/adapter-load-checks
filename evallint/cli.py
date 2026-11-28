# -*- coding: utf-8 -*-
"""命令行入口：evallint check <输出文件> [--train <训练集/题库>] [--json]"""
from __future__ import annotations

import argparse
import json
import sys

from .core import load_records, load_train_texts, report
from .installed import installed_check


def _fmt_pct(x):
    return "%.1f%%" % x


def _acc_str(a):
    """记录里没有 ok 字段时准确率是"没有"，不是 0%。"""
    return "未标注" if a is None else ("%.1f%%" % a)


MARK = {"ok": "[ok]", "warn": "[!!]", "bad": "[xx]", "info": "[--]", "na": "[na]"}
OWN = {"template": "模板", "model": "模型", "rubric": "判分口径", "design": "实验设计", "data": "数据"}


def _own(k):
    return ("（责任：%s）" % OWN[k]) if k in OWN else ""


def _thr(args):
    """命令行给的阈值：没给就用默认值，给了哪条改哪条。"""
    t = {}
    for name in ("gap_bad", "gap_warn", "broken", "miss"):
        v = getattr(args, name, None)
        if v is not None:
            t[name] = v
    if getattr(args, "gap_auto", False):
        t["gap_auto"] = True
    return t or None


def _add_thr_args(p):
    p.add_argument("--gap-bad", type=float, default=None,
                   help="三支口径差多少点判硬伤（默认 10）")
    p.add_argument("--gap-warn", type=float, default=None,
                   help="三支口径差多少点判提醒（默认 3）")
    p.add_argument("--broken", type=float, default=None,
                   help="失保率达到多少判保真提醒（默认 10%%）")
    p.add_argument("--miss", type=float, default=None,
                   help="漏项率达到多少判保真提醒（默认 30%%）")
    p.add_argument("--gap-auto", action="store_true",
                   help="判分硬伤线按样本量算（98/√n，下限 5 点），见 README「猜想」")


def print_human(rep):
    s, m, c, v = rep["scoring"], rep["mode"], rep["contam"], rep["verdict"]
    print("文件：%s" % rep["path"])
    print("条数：%d（其中数字题 %d）" % (s["n"], s["n_numeric"]))
    print("")
    print("[1] 判分口径                %s%s" % (MARK[v["scoring"]], _own(v.get("owner_scoring"))))
    gap = s.get("gap_points")
    gap_s = "n/a" if gap is None else ("%.1f" % gap)
    if s.get("n_numeric", 0):
        parts = " / ".join("%s %s" % (name, _fmt_pct(val)) for name, val in s["accs"])
        print("    数字题 %d 条：%s，最大差 %s 点；翻转 %d 条"
              % (s["n_numeric"], parts, gap_s, s["flips"]))
        if s.get("n_boxed") or s.get("n_after_hash"):
            print("    其它口径：\\boxed %s（n=%d）/ #### %s（n=%d）（诊断用，不投票）"
                  % (_fmt_pct(s.get("acc_boxed", 0.0)), s.get("n_boxed", 0),
                     _fmt_pct(s.get("acc_after_hash", 0.0)), s.get("n_after_hash", 0)))
    else:
        print("    没有数字题：口径对比不适用，只报答案行 %.1f%%" % s["acc_answer_line"])
    print("    全题答案行覆盖 %.0f%%（全题答案行准确率 %.1f%%）"
          % (s.get("answer_line_coverage", 0), s["acc_answer_line"]))
    if s.get("answer_line_nearmiss"):
        print("    另有 %d 条写成「答案是：」/「答：」，按没有答案行算"
              % s["answer_line_nearmiss"])
    if v.get("scoring_gap_within_na") is not None:
        print("    na 不等于平：两支口径实际差 %.1f 点（参考值，不判档）"
              % v["scoring_gap_within_na"])
    if s.get("tier_counts"):
        tc = s["tier_counts"]
        print("    两档提取：严格（只认「答案：」）%.1f%% / 宽松（末行剥前缀）%.1f%%；"
              "末行救回 %d 条，两档都读不到 %d 条（档位记 in verdict.tier=%s）"
              % (s.get("acc_tier_strict", 0.0), s.get("acc_tier_loose", 0.0),
                 s.get("tier_rescue", 0), tc.get("none", 0), v.get("tier", "-")))
    if s.get("loose_rescue"):
        print("    宽松口径（认「答案是 X」「答：X」）能多读对 %d 条：%.1f%% → %.1f%%"
              "（只作诊断，不参与判定）"
              % (s["loose_rescue"], s.get("acc_answer_line_numeric", 0.0),
                 s.get("acc_answer_line_loose", 0.0)))
    mg = s.get("misgrade") or {}
    if mg.get("n"):
        print("    疑似判分器漏读 %d 条（%.0f%%）：标成错，但全文末数对、末行取不到数"
              "（竖式/代码块）" % (mg["n"], mg["rate"]))
    if v.get("scoring_note"):
        print("    → " + v["scoring_note"])
    print("")
    print("[2] 作答模式                %s%s" % (MARK[v["mode"]], _own(v.get("owner_mode"))))
    print("    写步骤率 %.1f%%   裸数字 %.1f%%   平均 %.0f 字"
          % (m.get("step_rate", 0), m.get("bare_rate", 0), m.get("avg_chars", 0)))
    if v.get("mode_note"):
        print("    → " + v["mode_note"])
    print("")
    print("[3] 题集污染                %s%s" % (MARK[v["contam"]], _own(v.get("owner_contam"))))
    if c.get("checked", True):
        print("    题干重合 %d/%d   答案重合 %d   准确率 %s"
              % (c["question_overlap"], c["n"], c["gold_overlap"], _acc_str(c.get("acc"))))
    else:
        print("    题干重合 未检查（没给 --train）   准确率 %s" % _acc_str(c.get("acc")))
    if v.get("contam_note"):
        print("    → " + v["contam_note"])
    fd = rep.get("fid") or {}
    if fd:
        print("")
        print("[4] 保真                    %s%s" % (MARK[v.get("fid", "na")], _own(v.get("owner_fid"))))
        print("    保真 %d / 漏项 %d / 失保 %d / 无算式 %d / 不适用 %d   含数且保真 %.1f%%（%d 条）"
              % (fd["fid"], fd["miss"], fd["broken"], fd["none"], fd.get("na", 0), fd["both_rate"],
                 round(fd["both_rate"] * fd["n"] / 100)))
        if fd.get("faith_bad"):
            print("    其中保真里算错 %d 条（%.1f%%）：覆盖满 ≠ 算得对"
                  % (fd["faith_bad"], fd.get("faith_bad_rate", 0)))
        if v.get("fid_note"):
            print("    → " + v["fid_note"])
    if v.get("tpl") and v["tpl"] != "ok":
        print("")
        print("[5] 模板                    %s%s" % (MARK[v["tpl"]], _own(v.get("owner_tpl"))))
        ph = s.get("placeholder") or {}
        if ph.get("echo_count", 0) > ph.get("count", 0):
            print("    答案行带占位符的合计 %d 条（%.1f%%）：整条占掉 %d 条，后面补了数字 %d 条"
                  % (ph["echo_count"], ph.get("echo_rate", 0.0), ph.get("count", 0),
                     ph["echo_count"] - ph.get("count", 0)))
        if v.get("tpl_note"):
            print("    → " + v["tpl_note"])
    print("")
    print("总判定：%s" % {"ok": "[ok] 三项都过", "warn": "[!!] 有需要解释的地方", "bad": "[xx] 有硬伤"}[v["worst"]])
    if s["flip_examples"]:
        print("\n翻转样例（最多 5 条）：")
        for f in s["flip_examples"]:
            print("  #%d gold=%s  答案行=%s 末数=%s 末句=%s"
                  % (f["index"], f["gold"], f["answer_line"], f["last_number"],
                     f.get("last_sentence", "-")))
            print("      %s" % str(f["pred"]).replace("\n", " / ")[:120])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evallint", description="给一份评测输出做三项体检")
    sub = ap.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="判分一致性 / 模式率 / 疑似污染")
    c.add_argument("file", help="评测输出：evallint json（含 details）或逐行 jsonl")
    c.add_argument("--train", action="append", default=[],
                   help="训练集或题库（可多次给）：逐行 jsonl / 纯文本，用于重叠检查")
    c.add_argument("--json", action="store_true", help="输出机器可读的 JSON")
    c.add_argument("--strict", action="store_true", help="有 warn 也返回非零（CI 用）")
    c.add_argument("--extractor", default="answer_line",
                   choices=["answer_line", "last_number", "last_sentence", "boxed", "after_hash"],
                   help="主抽取口径（默认 answer_line；英文流水线用 boxed / after_hash）")
    _add_thr_args(c)

    sc = sub.add_parser("scan", help="批量：扫一个目录或通配符，汇总判定分布")
    sc.add_argument("paths", nargs="+", help="目录、文件或通配符（如 \"../eval-*.json\"）")
    sc.add_argument("--pattern", default="*.json", help="目录里取哪些文件（默认 *.json）")
    sc.add_argument("-r", "--recursive", action="store_true", help="目录递归")
    sc.add_argument("--train", action="append", default=[],
                    help="训练集或题库（所有文件共用）：用于重叠检查")
    sc.add_argument("--json", action="store_true", help="输出机器可读的 JSON")
    sc.add_argument("--strict", action="store_true", help="有 warn 也返回非零（CI 用）")
    sc.add_argument("--all", action="store_true", help="连 ok 的文件也列出来")
    sc.add_argument("--top", type=int, default=20, help="最多列多少个有问题的文件（默认 20）")
    _add_thr_args(sc)

    i = sub.add_parser("installed", help="[可选] 检查适配器到底装进模型没有（需要 peft）")
    i.add_argument("--base", required=True)
    i.add_argument("--adapter", required=True)
    i.add_argument("--load_4bit", action="store_true")

    a = sub.add_parser("all", help="按顺序体检：装法 → 环境纯净 → 权重纯净 → 三查")
    a.add_argument("--base", required=True)
    a.add_argument("--adapters", required=True, help="逗号分隔的适配器目录")
    a.add_argument("--weights", default="", help="合并权重，逗号分隔；给了才查权重纯净")
    a.add_argument("--file", default=None, help="评测输出；给了才做三查")
    a.add_argument("--train", action="append", default=[])
    a.add_argument("--dtype", default="auto",
                   choices=["auto", "float32", "bfloat16", "float16"],
                   help="加载精度；7B 用 auto/bfloat16，float32 会吃满内存")
    a.add_argument("--combination", default="linear",
                   help="peft 的 combination_type；非 linear 时权重纯净检查会跳过")
    a.add_argument("--json", action="store_true", help="输出机器可读的 JSON")

    args = ap.parse_args(argv)
    if args.cmd == "check":
        try:
            records = load_records(args.file)
        except FileNotFoundError:
            print("找不到文件：%s" % args.file)
            return 2
        except Exception as e:                      # noqa: BLE001
            print("读不了这个文件：%s\n  %s: %s" % (args.file, type(e).__name__, e))
            return 2
        if not records:
            # 空文件不能报"三项都过"——那不是通过，是没有东西可查
            print("文件里没有记录：%s" % args.file)
            return 2
        train = []
        if args.train:
            try:
                train = load_train_texts(args.train)
            except OSError as e:
                print(str(e))
                return 2
        rep = report(records, train, path=args.file, thr=_thr(args),
                     extractor=getattr(args, "extractor", "answer_line"))
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            print_human(rep)
        worst = rep["verdict"]["worst"]
        if worst == "bad" or (args.strict and worst == "warn"):
            return 1
        return 0

    if args.cmd == "scan":
        from .scan import print_scan, scan
        try:
            train = load_train_texts(args.train)
        except OSError as e:
            print(str(e))
            return 2
        res = scan(args.paths, train_texts=train, pattern=args.pattern,
                   recursive=args.recursive, thr=_thr(args))
        if not res["n_files"]:
            print("没有匹配到文件：%s" % " ".join(args.paths))
            return 2
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print_scan(res["rows"], res["errors"],
                       pattern=args.pattern if len(args.paths) == 1 else "",
                       show_all=args.all, top=args.top)
        if res["errors"]:
            # 读不了/空文件不是"没问题"，跟 check 一样返回 2
            return 2
        codes = [r["worst"] for r in res["rows"]]
        if "bad" in codes or (args.strict and "warn" in codes):
            return 1
        return 0

    if args.cmd == "installed":
        return installed_check(args.base, args.adapter, args.load_4bit)

    if args.cmd == "all":
        from .pipeline import run_all, print_all
        adapters = [x.strip() for x in args.adapters.split(",") if x.strip()]
        weights = [float(x) for x in args.weights.split(",")] if args.weights else []
        if weights and len(weights) != len(adapters):
            print("权重个数与适配器个数不一致")
            return 2
        rep = run_all(args.base, adapters, weights, args.file, args.train,
                      combination=args.combination, dtype=args.dtype)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            print_all(rep)
        ok = (not rep.get("stopped_at")) and all(s["ok"] for s in rep["steps"])
        return 0 if ok else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
