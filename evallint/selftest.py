# -*- coding: utf-8 -*-
"""evallint 自测：用合成数据验证每一条判定，不需要任何模型或外部文件。

跑法：python selftest.py
全部通过时退出码 0。
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evallint.core import report  # noqa: E402
from evallint import cli  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(("  [ok] " if cond else "  [xx] ") + name + (("  " + detail) if detail and not cond else ""))
    if not cond:
        FAIL.append(name)


def rec(q, gold, out, ok):
    return {"q": q, "gold": gold, "pred": out.strip().splitlines()[-1] if out.strip() else "", "ok": ok, "out": out}


# ---------------------------------------------------------------- 1. 干净样本
def case_clean():
    print("\n[case] 干净样本：两支口径一致、模式适中、无重合")
    recs = []
    for i in range(20):
        g = 100 + i
        out = "第一步：算出 %d\n答案：%d" % (g, g)
        recs.append(rec("题%d" % i, str(g), out, True))
    rep = report(recs, [])
    check("判分 ok", rep["verdict"]["scoring"] == "ok", str(rep["scoring"]))
    check("差 0 点", abs(rep["scoring"]["gap_points"]) < 1e-9, str(rep["scoring"]["gap_points"]))
    check("照做分步不算模板", rep["verdict"]["mode"] in ("ok", "warn", "info"), rep["verdict"]["mode"])
    check("无重合：满分只给提醒", rep["verdict"]["contam"] in ("ok", "warn"), rep["verdict"]["contam"])
    return recs


# ---------------------------------------------------------------- 1b. 没给训练集
def case_contam_unchecked():
    print("\n[case] 污染：没给训练集时报未检查，不报 ok")
    recs = [rec("同一道题 %d" % i, str(600 + i), "答案：%d" % (600 + i if i % 2 == 0 else 699), i % 2 == 0)
            for i in range(10)]
    rep = report(recs, [])
    check("没给训练集 → 未检查", rep["verdict"]["contam"] == "info", rep["verdict"]["contam"])
    check("checked 标成 False", rep["contam"]["checked"] is False, str(rep["contam"]["checked"]))
    check("note 写明没查", "没有查" in rep["verdict"].get("contam_note", ""), rep["verdict"].get("contam_note", ""))
    rep2 = report(recs, ["同一道题 %d" % i for i in range(10)])
    check("给了训练集 → 照旧判 bad", rep2["verdict"]["contam"] == "bad", rep2["verdict"]["contam"])


# ---------------------------------------------------------------- 2. 格式税
def case_format_tax():
    print("\n[case] 格式税：答案行抄了占位符，末数是对的 → 两支口径差很多")
    recs = []
    for i in range(20):
        g = 200 + i
        out = "第一步：%d + 1 = %d\n答案：后面直接跟数字" % (g - 1, g)  # 答案行没数字
        recs.append(rec("题%d" % i, str(g), out, True))
    rep = report(recs, [])
    # 2026-11-24：这批全抄占位符，判分那格改报不可比，锅归模板项（tpl）
    check("全抄占位符 → 判分报不可比", rep["verdict"]["scoring"] == "na",
          rep["verdict"]["scoring"])
    check("模板项判 bad", rep["verdict"]["tpl"] == "bad", str(rep["verdict"].get("tpl")))
    check("差 >= 3 点", rep["scoring"]["gap_points"] >= 3, str(rep["scoring"]["gap_points"]))
    check("逐条翻转 > 0", rep["scoring"]["flips"] > 0, str(rep["scoring"]["flips"]))


# ---------------------------------------------------------------- 3. 污染
def case_contam():
    print("\n[case] 污染：题干全在训练集里 + 满分")
    recs = []
    train = []
    for i in range(10):
        g = 300 + i
        q = "同一道题 %d" % i
        train.append(q)
        recs.append(rec(q, str(g), "答案：%d" % g, True))
    rep = report(recs, train)
    check("题干重合 10 条", rep["contam"]["question_overlap"] == 10, str(rep["contam"]["question_overlap"]))
    check("满分被判为可疑", rep["contam"]["ceiling_suspect"] is True)
    check("污染判 bad", rep["verdict"]["contam"] == "bad", rep["verdict"]["contam"])


# ---------------------------------------------------------------- 4. 模式极端
def case_mode_extreme():
    print("\n[case] 模式极端：全部只有一个数 → 裸数字 100%")
    recs = [rec("计算 题%d 等于多少？" % i, str(400 + i), str(400 + i), True) for i in range(10)]
    rep = report(recs, [])
    check("裸数字率 100%", abs(rep["mode"]["bare_rate"] - 100) < 1e-9, str(rep["mode"]["bare_rate"]))
    check("裸数字 → 无链判 warn/bad", rep["verdict"]["mode"] in ("warn", "bad"), rep["verdict"]["mode"])
    check("note 说明无链", "没写过程" in rep["verdict"].get("mode_note", ""), rep["verdict"].get("mode_note", ""))


# ---------------------------------------------------------------- 5. 数字形态
def case_numbers():
    print("\n[case] 数字形态：12.0 与 12、1,200 与 1200 是同一个答案；12 不能命中 120")
    from evallint.core import score_answer_line, score_last_number
    check("12.0 / 12", score_answer_line({"gold": "12.0", "out": "答案：12"}))
    check("1200 / 1,200", score_answer_line({"gold": "1200", "out": "答案：1,200"}))
    check("12 不等于 120", not score_answer_line({"gold": "12", "out": "答案：120"}))
    check("文字答案允许包含", score_answer_line({"gold": "Co", "out": "答案：Co 元素"}))
    check("末数认千分位", score_last_number({"gold": "1200", "out": "答案：1,200"}) is True)
    check("末数认全角负号", score_last_number({"gold": "-18", "out": "答案：－18"}) is True)
    # 1e11 量级上相对误差会放大到 ±126，"差 10"不能被放过
    check("大数差 10 判错", not score_answer_line(
        {"gold": "126657980379", "out": "答案：126657980369"}))


# ---------------------------------------------------------------- 6. 混合题集
def case_mixed_set():
    print("\n[case] 混合题集：答案行与末数同分母，不能把「分母不同」算成「判分差异」")
    recs = [
        {"q": "计算 3+5 等于多少？最后一行写：答案：", "gold": "8", "out": "答案：8", "ok": True},
        {"q": "计算 4+6 等于多少？最后一行写：答案：", "gold": "10", "out": "答案：10", "ok": True},
        {"q": "巴黎是哪个国家的首都？", "gold": "法国", "out": "答案：法国", "ok": True},
    ]
    rep = report(recs, [])
    s = rep["scoring"]
    check("数字题 2 条", s["n_numeric"] == 2, str(s["n_numeric"]))
    check("gap 为 0（同分母）", abs(s["gap_points"]) < 1e-9, str(s["gap_points"]))


# ---------------------------------------------------------------- 6b. 分数答案
def case_fraction():
    print("\n[case] 分数答案：gold 写成 1/2 不能被读成末数 2")
    from evallint.core import score_answer_line, score_last_number

    for g, got, want in (("1/2", "0.5", True), ("3/4", "0.75", True),
                         ("1/3", "0.333", True), ("2/3", "0.6667", True),
                         ("1/2", "0.4", False)):
        check("答案行 %s vs %s" % (g, got),
              score_answer_line({"gold": g, "out": "答案：" + got}) is want)
    check("末数口径也认分数", score_last_number({"gold": "1/2", "out": "答案：0.5"}) is True)


# ---------------------------------------------------------------- 6c. 三支尺子的翻转
def case_flip_all_three():
    print("\n[case] 翻转：末句那支对不上也算翻转（旧版只比答案行 vs 末数）")
    rec = {"q": "计算 3 + 5 等于多少？", "gold": "8",
           "out": "3 + 5 = 8\n答案：8。以上。", "ok": True}
    rep = report([rec], [])
    s = rep["scoring"]
    check("三支不一致计入翻转", s["flips"] == 1, str(s["accs"]))
    check("翻转样例带末句字段", s["flip_examples"] and "last_sentence" in s["flip_examples"][0],
          str(s["flip_examples"][:1]))


# ---------------------------------------------------------------- 6d. 保真投票
def case_fid_vote():
    print("\n[case] 保真参与总判定：改题（符号翻）超 10% 报 warn；只给一个数报 na")
    recs = []
    for i in range(10):
        a, b = 10 + i, 20 + i
        if i < 3:                             # 3/10 把减当加：改题了
            out = "%d + %d = %d\n答案：%d" % (a, b, a + b, a + b)
            recs.append({"q": "计算 %d - %d 等于多少？" % (a, b), "gold": str(a - b),
                         "out": out, "ok": False})
        else:
            recs.append({"q": "计算 %d - %d 等于多少？" % (a, b), "gold": str(a - b),
                         "out": "%d - %d = %d\n答案：%d" % (a, b, a - b, a - b), "ok": True})
    rep = report(recs, [])
    check("失保 30% 判 warn", rep["verdict"]["fid"] == "warn", rep["verdict"].get("fid_note", ""))
    check("总判定不再是 ok", rep["verdict"]["worst"] != "ok", rep["verdict"]["worst"])

    bare = [{"q": "计算 %d + %d 等于多少？" % (i, i), "gold": str(2 * i),
             "out": "答案：%d" % (2 * i), "ok": i % 2 == 0} for i in range(10)]
    rep2 = report(bare, [])
    check("只给数的题集报 na", rep2["verdict"]["fid"] == "na", rep2["verdict"].get("fid_note", ""))


# ---------------------------------------------------------------- 6e. 没有 ok 字段
def case_no_ok_field():
    print("\n[case] 记录没有 ok 字段：准确率报未标注，不能拿 0% 当满分指纹")
    recs = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
             "out": "答案：%d" % (i + 1)} for i in range(10)]
    rep = report(recs, ["计算 %d + 1 等于多少？" % i for i in range(10)])
    check("acc 报 None 不是 0", rep["contam"]["acc"] is None, str(rep["contam"]["acc"]))
    check("不误判满分指纹", rep["contam"]["ceiling_suspect"] is False)
    check("重合照旧抓得到", rep["verdict"]["contam"] == "bad", rep["verdict"]["contam"])


# ---------------------------------------------------------------- 6i. 判分器漏读
def case_misgrade():
    print("\n[case] 疑似漏读：竖式/代码块末行取不到数，被记成错")
    recs = []
    for i in range(10):
        g = 800 + i
        out = ("所以，最终的答案是：\n```\n  %d\n+ %d\n------\n  %d\n```"
               % (g - 40, 40, g))
        recs.append({"q": "计算 %d + 40 等于多少？" % (g - 40), "gold": str(g),
                     "out": out, "ok": False})
    mg = report(recs, [])["scoring"]["misgrade"]
    check("抓到 10 条", mg["n"] == 10, str(mg))
    check("rate 100%", abs(mg["rate"] - 100) < 1e-9, str(mg["rate"]))
    check("note 说明会漏读", "漏读" in report(recs, [])["verdict"].get("scoring_note", ""),
          report(recs, [])["verdict"].get("scoring_note", ""))

    # 末行有数的普通错答案，不算漏读
    plain = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1), "out": "答案是 99", "ok": False}
             for i in range(10)]
    check("普通错答案不算漏读", report(plain, [])["scoring"]["misgrade"]["n"] == 0)
    # 标成对的也不算
    good = [dict(r, ok=True) for r in recs]
    check("标成对的不算漏读", report(good, [])["scoring"]["misgrade"]["n"] == 0)


# ---------------------------------------------------------------- 7. 保真
def case_fidelity():
    print("\n[case] 保真：拆项/连加/括号算覆盖；真算错判失保；竖式报不适用")
    from evallint.fidelity import classify, fidelity_stats

    def one(name, q, out, want):
        got = classify({"q": q, "out": out, "gold": ""})
        check(name, got == want, got)

    one("拆项写法算覆盖", "计算 80 + 85 等于多少？",
        "把 85 拆成 80 和 5。\n80 + 80 = 160。\n160 + 5 = 165。\n答案：165", "保真")
    one("整式连加", "计算 47 + 88 + 32 等于多少？", "47 + 88 + 32 = 167\n答案：167", "保真")
    one("括号优先", "计算 (12+8)×3 等于多少？", "(12 + 8) × 3 = 60\n答案：60", "保真")
    # 覆盖判"算的是不是这道题"，不判算得对不对：这一步算错但覆盖满，仍是保真，
    # 由 fidelity_stats 的 faith_bad 单独数（论文 §3.3 的"保真 ≠ 对"）。
    one("算错但仍覆盖算保真", "计算 194 + 5 等于多少？", "194 + 5 = 209\n答案：209", "保真")
    one("符号翻了算失保", "计算 80 - 85 + 10 等于多少？", "80 + 85 = 165\n答案：165", "失保")
    one("题干数没出现判漏项", "计算 80 + 85 + 10 等于多少？",
        "80 + 85 = 165。\n答案：165", "漏项")
    one("只写答案判无算式", "计算 3 + 5 等于多少？", "答案：8", "无算式")

    st = fidelity_stats([{"q": "列竖式算 53-28", "out": "53\n-28\n----\n25", "gold": "25"}])
    check("竖式被标不适用", st["domain_ok"] is False, str(st["domain_note"]))

    # 干扰项题：题面给的无关数字本来就不该进链，漏项是结构性的，要报不适用
    distract = [{"q": "书店原有 100 本，卖出 20 本，另有 7 个分店，现在有多少本？",
                 "gold": "80",
                 "out": "分店数 7 与本问无关，忽略。\n100 - 20 = 80\n答案：80"} for _ in range(10)]
    sd = fidelity_stats(distract)
    check("干扰项题标不适用", sd["domain_ok"] is False, str(sd["domain_note"]))
    check("干扰项条数被数出来", sd.get("distract", 0) == 10, str(sd.get("distract")))
    # 一个干扰词都没有的普通题不能被误伤
    normal = [{"q": "计算 10 + 20 等于多少？", "gold": "30",
               "out": "10 + 20 = 30\n答案：30"} for _ in range(10)]
    check("普通题仍然适用", fidelity_stats(normal)["domain_ok"] is True,
          str(fidelity_stats(normal)["domain_note"]))

    from evallint.fidelity import steps_of
    st1 = steps_of("第一步：5361 + 7239 = 12590\n第二步：12590 - 2172 = 10418")
    check("整数差 10 必须判错（相对误差不许放水）", bool(st1) and st1[0][3] is False, str(st1[:1]))
    st2 = steps_of("第一步：4613 - 4787 = -174\n第二步：-174 + 1933 = 1759")
    check("负数中间结果不丢符号", len(st2) == 2 and all(s[3] for s in st2), str(st2))
    st3 = steps_of("17791541 × 7119 = 126657980369")
    check("大数差 10 判失保", bool(st3) and st3[0][3] is False, str(st3))


# ---------------------------------------------------------------- 6f. 差一个字的答案行
def case_answer_nearmiss():
    print("\n[case] 「答案是：」不算答案行，但要单独数出来（解释覆盖率为什么低）")
    recs = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
             "out": "第一步：%d + 1 = %d\n答案是：%d" % (i, i + 1, i + 1), "ok": True}
            for i in range(10)]
    rep = report(recs, [])
    s = rep["scoring"]
    check("不算答案行（覆盖 0%）", abs(s["answer_line_coverage"]) < 1e-9,
          str(s["answer_line_coverage"]))
    check("差一个字的写法被数出来", s["answer_line_nearmiss"] == 10,
          str(s["answer_line_nearmiss"]))
    # 正牌写法不能被算成差一个字的
    ok = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
           "out": "答案：%d" % (i + 1), "ok": True} for i in range(5)]
    check("「答案：」不计入差一个字的", report(ok, [])["scoring"]["answer_line_nearmiss"] == 0)


# ---------------------------------------------------------------- 6g. 模板占位符
def _ph_recs(n, k, start=700):
    """n 条记录，前 k 条把模板占位符抄进答案行，其余正常。"""
    out = []
    for i in range(n):
        g = start + i
        line = "答案：后面直接跟数字。" if i < k else ("答案：%d" % g)
        out.append({"q": "计算 %d + 1 等于多少？" % (g - 1), "gold": str(g),
                    "out": "第一步：%d + 1 = %d\n%s" % (g - 1, g, line), "ok": True})
    return out


def case_template_placeholder():
    print("\n[case] 模板占位符：单列成第 5 项，判分那格报不可比，责任算模板")
    recs = _ph_recs(20, 6)
    rep = report(recs, [])
    ph = rep["scoring"]["placeholder"]
    v = rep["verdict"]
    check("反复出现的占位符被抓到", ph["count"] == 6, str(ph))
    check("6/20 = 30% 判模板 bad", v["tpl"] == "bad", str(v.get("tpl")))
    check("判分报不可比（na）", v["scoring"] == "na", str(v["scoring"]))
    check("原来的判分档留在 JSON 里", v.get("scoring_unpolluted") in ("ok", "warn", "bad", "info"),
          str(v.get("scoring_unpolluted")))
    check("责任归模板（tpl 那格）", v.get("owner_tpl") == "template", str(v.get("owner_tpl")))
    check("判分那格不再重复认领", v.get("owner_scoring") == "-", str(v.get("owner_scoring")))
    check("note 说明是尺子量错了", "不可比" in v.get("scoring_note", ""), v.get("scoring_note", ""))
    check("note 说明先改模板", "先改模板" in v.get("scoring_note", ""), v.get("scoring_note", ""))

    # 10%~30%：只提醒，不把判分那格判死（部分被污染，但尺子上的数还有参考价值）
    rep15 = report(_ph_recs(40, 10), [])          # 25%
    check("10 条/40 条 = 25% 判模板 warn", rep15["verdict"]["tpl"] == "warn",
          str(rep15["verdict"].get("tpl")))
    check("模板 warn 时判分照旧算", rep15["verdict"]["scoring"] != "na",
          str(rep15["verdict"]["scoring"]))

    # 条数不到 5 条不改档：三五个样本算百分比没意义
    rep4 = report(_ph_recs(20, 4), [])            # 20%，但只有 4 条
    check("4 条（20%）不进档，只看不改", rep4["verdict"]["tpl"] == "info",
          str(rep4["verdict"].get("tpl")))
    check("4 条时判分不动", rep4["verdict"]["scoring"] != "na",
          str(rep4["verdict"]["scoring"]))
    check("4 条时 note 说明条数不够", "不够" in (rep4["verdict"].get("tpl_note") or "")
          or "不到" in (rep4["verdict"].get("tpl_note") or ""),
          str(rep4["verdict"].get("tpl_note")))

    # 模板写在 q 里、答案行原样抄回来
    recs2 = [{"q": "计算 %d + 1 等于多少？最后一行写：答案：后面直接跟数字。" % i,
              "gold": str(i + 1), "out": "答案：后面直接跟数字。", "ok": False} for i in range(10)]
    rep2 = report(recs2, [])
    check("题面里的占位符也算", rep2["scoring"]["placeholder"]["count"] == 10,
          str(rep2["scoring"]["placeholder"]))
    check("题面占位符 10/10 判 bad", rep2["verdict"]["tpl"] == "bad",
          str(rep2["verdict"].get("tpl")))

    # 答案本来就重复（天空是蓝色）不能被当占位符
    recs3 = [{"q": "第 %d 题：天空是什么颜色？" % i, "gold": "蓝色", "out": "答案：蓝色", "ok": True}
             for i in range(10)]
    rep3 = report(recs3, [])
    check("重复的正确答案不算占位符", rep3["scoring"]["placeholder"]["count"] == 0)
    check("没有占位符时模板项 ok", rep3["verdict"]["tpl"] == "ok",
          str(rep3["verdict"].get("tpl")))

    # 反例：统一拒答也会"同一串文字反复出现"，但那是模型的问题，不是模板在教它写错字
    refus = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
              "out": "先算一下。\n答案：我无法确定", "ok": False} for i in range(120)]
    rej = report(refus, [])
    check("统一拒答不算占位符", rej["scoring"]["placeholder"]["count"] == 0,
          str(rej["scoring"]["placeholder"]))
    check("统一拒答时模板项 ok", rej["verdict"]["tpl"] == "ok",
          str(rej["verdict"].get("tpl")))
    check("统一拒答时判分照旧算", rej["verdict"]["scoring"] != "na",
          str(rej["verdict"]["scoring"]))
    meta = [{"q": "第 %d 题：这个词什么意思？" % i, "gold": "蓝色",
             "out": "答案：结果如上", "ok": False} for i in range(120)]
    check("只提「结果」不算写法说明", report(meta, [])["scoring"]["placeholder"]["count"] == 0)

    # 论文里那套老模板只给名词（「最后一行写『答案：内容』」），短名词也得抓
    def _line_case(line, n=60, k=40):
        recs = []
        for i in range(n):
            g = 900 + i
            out = (("先算一下：%d + 1 = %d\n%s" % (g - 1, g, line)) if i < k
                   else "答案：%d" % g)
            recs.append({"q": "计算 %d + 1 等于多少？" % (g - 1), "gold": str(g),
                         "out": out, "ok": None})
        return report(recs, [])

    for word in ("答案：内容", "答案：结果", "答案：最终结果", "答案：待填"):
        check("短名词占位符「%s」" % word[3:], _line_case(word)["verdict"]["tpl"] == "bad",
              str(_line_case(word)["verdict"].get("tpl")))

    # 题面示例正好是正确答案（「答案：蓝色」问天气）——模型答对了，不是抄模板
    okq = [{"q": "第 %d 题：天空是什么颜色？最后一行写：答案：蓝色。" % i,
            "gold": "蓝色", "out": "答案：蓝色", "ok": True} for i in range(12)]
    check("题面示例就是正确答案时不算", report(okq, [])["scoring"]["placeholder"]["count"] == 0)

    # 推脱指代（「（见下）」「结果如上」）是模型的锅，不是模板
    ptr = [{"q": "第 %d 题：这个词什么意思？" % i, "gold": "蓝色",
            "out": "答案：（见下）", "ok": False} for i in range(120)]
    check("指代别处不算占位符", report(ptr, [])["scoring"]["placeholder"]["count"] == 0)

    # 合计口径：占位符后面补了数字的也数——论文 §3.2 那个 49.2% 就是这个数（44+15/120）
    mix = []
    for i in range(60):
        g = 1500 + i
        if i < 20:
            line = "答案：后面直接跟数字。"
        elif i < 30:
            line = "答案：后面直接跟数字是%d。" % g
        else:
            line = "答案：%d" % g
        mix.append({"q": "计算 %d + 1 等于多少？" % (g - 1), "gold": str(g),
                    "out": "先算：%d + 1 = %d\n%s" % (g - 1, g, line), "ok": None})
    phm = report(mix, [])["scoring"]["placeholder"]
    check("整条占掉的算 20 条", phm["count"] == 20, str(phm["count"]))
    check("合计口径算 30 条（含后面补数字的）", phm["echo_count"] == 30,
          str(phm.get("echo_count")))
    check("合计比例 50%", abs(phm.get("echo_rate", 0) - 50.0) < 1e-9, str(phm.get("echo_rate")))


# ---------------------------------------------------------------- 6h. 答案提取
def case_loose_extraction():
    print("\n[case] 答案提取：写成「答案是 X」严格读不到，宽松能读（只作诊断不投票）")
    recs = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
             "out": "所以答案是 %d。" % (i + 1), "ok": True} for i in range(10)]
    rep = report(recs, [])
    s = rep["scoring"]
    check("严格答案行为 0", abs(s["acc_answer_line"]) < 1e-9, str(s["acc_answer_line"]))
    check("宽松口径 100%", abs(s["acc_answer_line_loose"] - 100) < 1e-9,
          str(s["acc_answer_line_loose"]))
    check("救回 10 条", s["loose_rescue"] == 10, str(s["loose_rescue"]))
    check("note 说明是字面写法", "答案是" in rep["verdict"].get("scoring_note", ""),
          rep["verdict"].get("scoring_note", ""))

    # 抄占位符的，宽松口径同样读不出来：那不是"写法不对"，是"没写答案"
    bad = [{"q": "计算 %d + 1 等于多少？" % i, "gold": str(i + 1),
            "out": "答案：后面直接跟数字。", "ok": True} for i in range(10)]
    check("占位符宽松也读不出来", report(bad, [])["scoring"]["loose_rescue"] == 0)


# ---------------------------------------------------------------- 8. 污染变体
def case_two_tiers():
    print("\n[case] 两档口径：严格只认「答案：」行，宽松取末行剥前缀（2026-11-26）")
    from evallint.core import score_answer_tiered as T

    a = T({"gold": "853", "out": "答案：853"})
    check("标准答案行：两档都过", a["strict"] and a["loose"], str(a))
    b = T({"gold": "853", "out": "所以答案是 853。"})
    check("「所以答案是」：只算宽松", not b["strict"] and b["loose"], str(b))
    c = T({"gold": "853", "out": "第一步 608+245\n所以 853"})
    check("末行裸数字：只算宽松", not c["strict"] and c["loose"], str(c))
    d = T({"gold": "853", "out": "答案：后面直接跟数字。"})
    check("占位符：两档都不过", (not d["strict"]) and (not d["loose"]), str(d))
    e = T({"gold": "答案：Co", "out": "答案：Co"})
    check("gold 自带「答案：」前缀也能比", e["strict"] and e["loose"], str(e))
    f = T({"gold": "757", "out": "计算如下\n\\[ 559 + 198 = 757 \\]"})
    check("末行算式里的末数：宽过严不过", (not f["strict"]) and f["loose"], str(f))
    # 整批都只有末行时，档位记 last_line；混着时记 mixed
    rep = report([{"q": "计算 %d + 1" % i, "gold": str(i + 1), "out": str(i + 1)}
                  for i in range(10)], [])
    check("全走末行 → verdict.tier=last_line", rep["verdict"].get("tier") == "last_line",
          str(rep["verdict"].get("tier")))
    check("严格 0 / 宽松 100", abs(rep["scoring"]["acc_tier_strict"]) < 1e-9
          and abs(rep["scoring"]["acc_tier_loose"] - 100) < 1e-9,
          "%s / %s" % (rep["scoring"]["acc_tier_strict"], rep["scoring"]["acc_tier_loose"]))


def case_skel_template():
    print("\n[case] 句式模板：题面没要求分步，但输出撞同一个句骨（2026-11-26）")
    recs = [{"q": "计算 %d + %d 等于多少？" % (i, i + 1),
             "gold": str(i + i + 1),
             "out": "先算个位，再算十位，最后合起来得到答案%d。" % (i + i + 1)}
            for i in range(1, 11)]
    rep = report(recs, [])
    check("句式一致 → mode warn", rep["verdict"]["mode"] == "warn", str(rep["verdict"]["mode"]))
    check("note 点名句骨", "句骨" in rep["verdict"].get("mode_note", ""),
          rep["verdict"].get("mode_note", ""))

    # 题面明确要求分步：同一批输出算"照做"，不判
    asked = [dict(r, q="请先分步思考。计算 %d + %d 等于多少？" % (i, i + 1)) for i, r in enumerate(recs)]
    rep2 = report(asked, [])
    check("题面要求分步 → 不判框死", rep2["verdict"]["mode"] == "info", str(rep2["verdict"]["mode"]))


def case_contam_variants():
    print("\n[case] 污染：同题换提示语、训练集带答案字段")
    q = "计算 47 + 88 等于多少？请先分步思考，最后一行写：答案：后面直接跟数字。"
    recs = [{"q": q, "gold": "135", "out": "答案：135", "ok": True}]
    rep = report(recs, ["计算 47 + 88 等于多少？"])
    check("同题换提示语被抓", rep["contam"]["question_overlap"] == 1, str(rep["contam"]))
    rep2 = report(recs, ["另一道题？\t135"])
    check("答案字段重合被抓", rep2["contam"]["gold_overlap"] == 1, str(rep2["contam"]))


# ---------------------------------------------------------------- 9. CLI 端到端
def case_bom():
    print("\n[case] 带 BOM 的 jsonl（Windows 上另存常见）能读")
    from evallint.core import load_records
    d = tempfile.mkdtemp()
    p = os.path.join(d, "bom.jsonl")
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write('{"q": "计算 1 + 1 等于多少？", "gold": "2", "out": "答案：2", "ok": true}\n')
    try:
        recs = load_records(p)
        check("BOM 不影响读取", len(recs) == 1 and recs[0]["gold"] == "2", str(recs[:1]))
    except Exception as e:                      # noqa: BLE001
        check("BOM 不影响读取", False, repr(e))
    shutil.rmtree(d, ignore_errors=True)


def case_scan(clean_records):
    print("\n[case] 批量扫描：目录/递归/空文件/分布与返回码")
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "sub"))
    okp = os.path.join(d, "a-ok.json")
    with open(okp, "w", encoding="utf-8") as f:
        json.dump({"details": clean_records}, f, ensure_ascii=False)
    bad = [rec("同一道题 %d" % i, str(500 + i), "答案：%d" % (500 + i), True) for i in range(10)]
    badp = os.path.join(d, "b-bad.json")
    with open(badp, "w", encoding="utf-8") as f:
        json.dump({"details": bad}, f, ensure_ascii=False)
    tr = os.path.join(d, "train.txt")
    with open(tr, "w", encoding="utf-8") as f:
        f.write("\n".join("同一道题 %d" % i for i in range(10)))
    open(os.path.join(d, "c-empty.json"), "w", encoding="utf-8").close()
    subp = os.path.join(d, "sub", "d-ok.json")
    with open(subp, "w", encoding="utf-8") as f:
        json.dump({"details": clean_records}, f, ensure_ascii=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(["scan", d, "--train", tr])
    out = buf.getvalue()
    check("分布里有 warn 和 bad", "warn 1" in out and "bad 1" in out, out[:200])
    check("空文件单列成读不了", "c-empty.json" in out and "空文件" in out, out[:200])
    check("有读不了的文件 → 返回 2", code == 2, str(code))

    buf = io.StringIO()
    with redirect_stdout(buf):
        code2 = cli.main(["scan", d, "--train", tr, "--json"])
    try:
        blob = json.loads(buf.getvalue())
    except Exception:                           # noqa: BLE001
        blob = None
    check("--json 可解析", blob is not None)
    if blob:
        check("非递归时 3 个文件", blob["n_files"] == 3, str(blob.get("n_files")))
        check("空文件进 errors 不进分布", len(blob["errors"]) == 1 and len(blob["rows"]) == 2,
              "%d/%d" % (len(blob["errors"]), len(blob["rows"])))

    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.main(["scan", d, "-r", "--json"])
    blob2 = json.loads(buf.getvalue())
    check("-r 时把子目录也算上", blob2["n_files"] == 4, str(blob2.get("n_files")))

    buf = io.StringIO()
    with redirect_stdout(buf):
        code3 = cli.main(["scan", os.path.join(d, "nope-*.json")])
    check("没匹配到文件 → 返回 2", code3 == 2, str(code3))
    shutil.rmtree(d, ignore_errors=True)


def case_cli(clean_records):
    print("\n[case] CLI：写文件 → 跑 check → 看返回码")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "eval.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"tag": "selftest", "details": clean_records}, f, ensure_ascii=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(["check", p])
    out = buf.getvalue()
    check("干净样本返回 0", code == 0, str(code))
    check("输出含三项", all(k in out for k in ("判分口径", "作答模式", "题集污染")), out[:80])

    # 污染文件应当返回 1
    p2 = os.path.join(d, "bad.json")
    bad = [rec("同一道题 %d" % i, str(500 + i), "答案：%d" % (500 + i), True) for i in range(10)]
    with open(p2, "w", encoding="utf-8") as f:
        json.dump({"details": bad}, f, ensure_ascii=False)
    tr = os.path.join(d, "train.txt")
    with open(tr, "w", encoding="utf-8") as f:
        f.write("\n".join("同一道题 %d" % i for i in range(10)))
    buf = io.StringIO()
    with redirect_stdout(buf):
        code2 = cli.main(["check", p2, "--train", tr])
    check("污染样本返回 1", code2 == 1, str(code2))

    # json 输出可解析
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.main(["check", p, "--json"])
    try:
        blob = json.loads(buf.getvalue())
        parsed = True
    except Exception:
        parsed = False
    check("--json 可解析", parsed)

    # 空文件、不存在的文件：返回 2，不能当"三项都过"
    pe = os.path.join(d, "empty.jsonl")
    open(pe, "w", encoding="utf-8").close()
    buf = io.StringIO()
    with redirect_stdout(buf):
        code3 = cli.main(["check", pe])
    check("空文件返回 2", code3 == 2, str(code3))
    buf = io.StringIO()
    with redirect_stdout(buf):
        code4 = cli.main(["check", os.path.join(d, "nope.json")])
    check("文件不存在返回 2", code4 == 2, str(code4))
    shutil.rmtree(d, ignore_errors=True)


def case_extractor():
    print("\n[case] 可插拔口径：boxed 优先于末数、容忍空格写法、#### 能读、能当主口径")
    from evallint.core import extract_boxed, extract_after_hash, check_scoring
    t = "she walks the remaining 6 miles at \\(\\boxed{6}\\) mph over the entire 12-mile trail."
    check("boxed 取 6 不取尾句的 12", extract_boxed(t) == "6", str(extract_boxed(t)))
    spaced = r"Therefore it is \boxed {75} dollars."
    check("boxed 容忍空格写法", extract_boxed(spaced) == "75", str(extract_boxed(spaced)))
    check("#### 之后取数", extract_after_hash("reasoning #### 18") == "18",
          str(extract_after_hash("reasoning #### 18")))
    recs = [
        dict(q="A has 1+1?", gold="2", out=r"so the total is \boxed{2}, after 3 steps"),
        dict(q="A has 2+2?", gold="4", out=r"so the total is \boxed{4}, after 5 steps"),
        dict(q="A has 3+3?", gold="6", out=r"so the total is \boxed{6}, after 7 steps"),
    ]
    s = check_scoring(recs, extractor="boxed")
    check("主口径切到 boxed", s["extractor"] == "boxed" and s["accs"][0][0] == "boxed",
          str(s["accs"]))
    check("boxed 口径全对而末数口径被尾句带偏", s["accs"][0][1] == 100.0 and s["accs"][1][1] < 100.0,
          "%s" % (s["accs"],))


def main():
    print("evallint selftest")
    clean = case_clean()
    case_contam_unchecked()
    case_format_tax()
    case_contam()
    case_mode_extreme()
    case_numbers()
    case_mixed_set()
    case_fraction()
    case_flip_all_three()
    case_fid_vote()
    case_no_ok_field()
    case_fidelity()
    case_contam_variants()
    case_answer_nearmiss()
    case_template_placeholder()
    case_loose_extraction()
    case_two_tiers()
    case_skel_template()
    case_extractor()
    case_misgrade()
    case_bom()
    case_scan(clean)
    case_cli(clean)
    print("")
    if FAIL:
        print("失败 %d 项：%s" % (len(FAIL), ", ".join(FAIL)))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
