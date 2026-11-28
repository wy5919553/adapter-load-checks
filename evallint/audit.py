# -*- coding: utf-8 -*-
"""逐项体检检查器本身：每个检测项挑它最容易错的输入，看它答得对不对。

这不是自测（selftest 验的是"该判的能判到"），是反过来的——找它判错的地方。
每条写清楚"期望"和"理由"，判不对就打印出来，人工确认是真 bug 还是域外。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evallint.core import (report, score_answer_line, score_last_number,
                           score_answer_line_loose, check_contamination)  # noqa: F401

BAD = []
LIMITS = []


def check(item, name, got, want, why=""):
    ok = got == want
    print("  [%s] %-8s %-34s got=%r want=%r %s"
          % ("ok" if ok else "XX", item, name, got, want, ("" if ok else "(" + why + ")")))
    if not ok:
        BAD.append((item, name, got, want, why))


def limit(item, name, got, why):
    """已知的域外/不判项：不算 bug，但要写在这儿，别让人以为它是通过。"""
    print("  [--] %-8s %-34s got=%r  %s" % (item, name, got, why))
    LIMITS.append((item, name, got, why))


def rec(q, gold, out, ok=True):
    return {"q": q, "gold": gold, "out": out, "pred": out.strip().splitlines()[-1] if out.strip() else "",
            "ok": ok}


print("== 判分口径：答案行 ==")
check("scoring", "百分数相同", score_answer_line(rec("占比多少？", "35%", "答案：35%")), True)
check("scoring", "百分数 vs 小数", score_answer_line(rec("占比多少？", "0.35", "答案：35%")), True,
      "0.35 和 35% 是同一个数吗？现在判不等")
check("scoring", "带单位", score_answer_line(rec("多少元？", "46元", "答案：46 元")), True)
check("scoring", "科学计数法", score_answer_line(rec("多少？", "1500", "答案：1.5e3")), True,
      "1.5e3 是 1500，现在读不出来")
limit("scoring", "中文数字", score_answer_line(rec("多少？", "123", "答案：一百二十三")),
      "域外：全语料答案行里只有 12/41444 条这么写，不认")
check("scoring", "括号负号", score_answer_line(rec("多少？", "-18", "答案：（－18）")), True)
check("scoring", "空格分隔千位", score_answer_line(rec("多少？", "1200", "答案：1 200")), True,
      "空格千分位")
check("scoring", "约等于", score_answer_line(rec("多少？", "853", "答案：约 853")), True)

print("\n== 判分口径：末数 ==")
check("scoring", "末数百分数", score_last_number(rec("占比多少？", "35%", "所以是 35%。")), True)
check("scoring", "末数科学计数法", score_last_number(rec("多少？", "1500", "得到 1.5e3")), True,
      "1.5e3 被读成 3")

print("\n== 作答模式 ==")
from evallint.core import looks_like_steps, check_mode
check("mode", "竖式算步骤", looks_like_steps("53\n-28\n---\n25"), True, "竖式没有算式符号")
check("mode", "两行数字算步骤", looks_like_steps("12590\n10418"), True)
check("mode", "单行答案不算步骤", looks_like_steps("答案：853"), False)
check("mode", "一句话带数字不算步骤", looks_like_steps("结果是 853"), False)

print("\n== 题集污染 ==")
# 题干只差数字：模板相同但不是同一道题
train = ["计算 12 + 34 等于多少？"]
recs = [rec("计算 56 + 78 等于多少？", "134", "答案：134")]
c = check_contamination(recs, train)
check("contam", "只差数字不算重合", c["question_overlap"], 0)
# 长题干前 300 字相同、后面不同
long_a = "请阅读以下材料并回答：" + "材料" * 200 + "问题一：多少？"
long_b = "请阅读以下材料并回答：" + "材料" * 200 + "问题二：多少？"
c2 = check_contamination([rec(long_b, "1", "答案：1")], [long_a])
check("contam", "长题干截断后误判", c2["question_overlap"], 0,
      "_qkey 截到 300 字，后半不同的两条会撞")

print("\n== 保真 ==")
from evallint.fidelity import classify
check("fid", "题干序号不算项", classify(rec("第 3 题：计算 80 + 85 等于多少？", "165",
                                            "80 + 85 = 165\n答案：165")), "保真",
      "题干里的 3 被当成一项，判漏项")
check("fid", "拆项+序号", classify(rec("第 2 题：计算 47 + 88 等于多少？", "135",
                                      "47 + 88 = 135\n答案：135")), "保真")
check("fid", "无关键词的竖式", classify(rec("计算 53-28", "25", "53\n-28\n---\n25")), "无算式")

print("\n== 汇总 ==")
print("不合格 %d 条，域外 %d 条" % (len(BAD), len(LIMITS)))
for b in BAD:
    print("  - %s / %s：got=%r want=%r %s" % b)
sys.exit(1 if BAD else 0)
