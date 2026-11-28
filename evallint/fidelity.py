# -*- coding: utf-8 -*-
"""保真检查：算式链有没有按题干逐项算、相邻两条接不接得上、答案是不是蒙的。

四类：保真（覆盖全部项且每步成立）、漏项（只覆盖一部分）、失保（数或符号跟题干对不上，即改题）、
无算式（只给一个数）。另给一支"含数且保真"——答案出现在输出里、且链是干净的。

判据的适用域（写进 domain_note，由调用方决定报 na 还是报错）：
  - 竖式写法（借位/退位/逐位对齐）不适用——本尺子按"左到右一行式"解析；
  - 拆项写法（把 85 拆成 80 和 5）**适用**：拆项句被当成一步，原数算已覆盖；
  - 换序（先算后面的项再回头）**适用**：只要求每步成立、题干数都出现过，不要求顺序连贯。
"""
from __future__ import annotations

import ast
import operator
import re

# 等式两边都允许是表达式：LaTeX 会把 "31 × (60 + 58) = 31 × 118" 这种展开式写成两边式子。
# 空格用 [ \t] 不用 \s：否则右式会跨行把下一行的数字一起吃掉。
# 左式允许以负号开头：中间结果是负数时（4613 - 4787 = -174，下一行 -174 + 1933），
# 不认负号会把下一步读成 "174 + 1933"，凭空多出一条失保。
_EQCHARS = r"0-9 \t+×xX*÷/().（）,-"
EQ_RE = re.compile(
    r"(-?[0-9(（][%s]*)\s*[=＝]\s*(-?[0-9(（][%s]*|[0-9]+)" % (_EQCHARS, _EQCHARS))
SPLIT_RE = re.compile(
    r"把\s*(-?\d+(?:\.\d+)?)\s*拆成\s*(-?\d+(?:\.\d+)?)\s*(?:和|与|加|\+)\s*(-?\d+(?:\.\d+)?)")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
# 题干里的序号（"第 3 题"）不是要算的项：不剥掉会被当成漏项，白报一条
_ORDINAL_RE = re.compile(r"第\s*\d+\s*[题问条步项]")

VERTICAL_HINT = ("竖式", "借位", "退位", "对齐数位", "列竖式",
                 "借1", "借一", "个位数", "十位数", "百位数", "千位数", "从个位",
                 # 2026-11-25：第一位复现者举的 4 条反例——「（个位）」「首位」「第二位」
                 # 这类数位提示在竖式里常见，旧词表认不出，被系统性地判成失保/无算式。
                 "（个位）", "(个位)", "首位", "第二位", "第三位")

# 干扰项题（题面故意给无关数字，模型要挑出该忽略的那些）：
# 正确的链本来就不该出现这些数，所以"覆盖"一定不满——尺子在这儿无效，不是模型漏项。
# 2026-11-24 试出来的：eval-closed-if-chk 漏项 85% 是这么来的（模型自己标了"忽略"）。
DISTRACT_HINT = ("忽略", "无关", "不计入", "不参与运算", "干扰项", "多余")


def _latex(s):
    r"""把 LaTeX 的运算符与定界符换成普通写法，免得 \( \times \) 把算式切碎。"""
    t = str(s or "")
    t = re.sub(r"\\times|\\cdot", "*", t)
    t = re.sub(r"\\div", "/", t)
    t = re.sub(r"\\[()\[\]]", "", t)
    return t.replace("$", "")

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def _canon(s):
    """数字的规范写法：135.0 → '135'，0.50 → '0.5'，1,200 → '1200'。"""
    try:
        f = float(str(s).replace(",", ""))
    except (TypeError, ValueError):
        return _norm_text(s)
    return str(int(f)) if float(f).is_integer() else ("%g" % f)


def _norm_text(s):
    return re.sub(r"\s+", "", str(s or ""))


def _close(x, y):
    """两边是不是同一个数。

    整数必须精确相等——原来用 0.2% 相对误差，12600 和 12590 会判成同一个数，
    四位数的整数加法错 10 也能过，等于把"滑一手"全放过去了。
    非整数才按三位小数算（"1/3 = 0.333"），差 1 个单位仍算错。
    """
    fx, fy = float(x), float(y)
    if fx.is_integer() and fy.is_integer():
        return fx == fy
    return abs(fx - fy) <= 1e-3


def _eval_expr(s):
    """对左式求值：支持 + - * / 括号，全角符号先归一。解析不了返回 None。"""
    # 列表序号 "1. 9201 + 4477"：不剥掉会被读成小数 1.9201
    s = re.sub(r"^\s*\d+\.\s+(?=[\d(（])", "", str(s or ""))
    t = (s.replace("×", "*").replace("x", "*").replace("X", "*")
          .replace("÷", "/").replace("（", "(").replace("）", ")")
          .replace("－", "-").replace("＋", "+"))
    t = re.sub(r"\s+", "", t).replace(",", "")
    # LaTeX 的 \( ... \) 会被左式正则连开头的 "(" 一起吃进来；括号不配对时剥掉
    while t.startswith("(") and t.count("(") > t.count(")"):
        t = t[1:]
    while t.endswith(")") and t.count(")") > t.count("("):
        t = t[:-1]
    try:
        tree = ast.parse(t, mode="eval")
    except SyntaxError:
        return None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError("unsupported expr")

    try:
        return ev(tree)
    except Exception:
        return None


def steps_of(text):
    """取出所有 "左式 = 右值/右式" 步骤：[(左式, 求值, 右值, 是否成立), ...]。"""
    out = []
    for m in EQ_RE.finditer(_latex(text)):
        lhs, rhs = m.group(1), m.group(2)
        v = _eval_expr(lhs)
        r = _eval_expr(rhs)
        if v is None or r is None:
            continue
        out.append((lhs, v, r, _close(v, r)))
    return out


def split_steps(text):
    """取出拆项句："把 85 拆成 80 和 5" → [(85, 80, 5, 是否成立), ...]。"""
    out = []
    for m in SPLIT_RE.finditer(_latex(text)):
        a, b, c = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        out.append((m.group(1), m.group(2), m.group(3), _close(b + c, a)))
    return out


def _boundary_num(n, text):
    return re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d.])", text) is not None


# ---------------------------------------------------------------- 同号覆盖
# 论文的保真尺子看的是"题干每一项有没有以同号出现"：58 - 31 写成 58 + 31，
# 数是出现了，但符号翻了——那是改了题，不是漏项。这里把符号也带上。
_ITEM_TOK = re.compile(r"(\d+(?:\.\d+)?)|([+\-*/×÷xX])")
_QEXPR_RE = re.compile(r"计算\s*(.+?)\s*等于多少")


def _expr_items(expr):
    """算式 → [(符号, 数值)]；'58 - 31 + 51' → [(1,58),(-1,31),(1,51)]。"""
    s = _latex(expr)
    s = (s.replace("×", "*").replace("x", "*").replace("X", "*")
          .replace("÷", "/").replace("（", "(").replace("）", ")")
          .replace("－", "-").replace("＋", "+"))
    items, sign, seen = [], 1, False
    for m in _ITEM_TOK.finditer(s):
        if m.group(1):
            items.append((sign, float(m.group(1))))
            seen = True
        else:
            sign = -1 if m.group(2) == "-" else 1
    return items if seen else None


def _q_items(q_text):
    """题干里的项：优先取「计算 … 等于多少」中间的表达式，取不到就整句。"""
    q_text = _ORDINAL_RE.sub("", str(q_text or ""))
    m = _QEXPR_RE.search(q_text)
    expr = m.group(1) if m else q_text
    items = _expr_items(expr)
    if not items:
        items = _expr_items(q_text)
    return items


def _out_items(steps, splits):
    """输出里的项：每条等式的左边（带符号），加上拆项句的三个数。"""
    items = []
    for lhs, _, rhs, _ in steps:
        got = _expr_items(lhs)
        if got:
            items.extend(got)
    for a, b, c, _ in splits:
        items.extend([(1, float(a)), (1, float(b)), (1, float(c))])
    return items


def _covered(q_items, out_items):
    """题干有几项在输出里以同号出现过（多份按出现次数配，重复的项不会被一份顶两次）。"""
    pool = list(out_items)
    got = 0
    for sign, val in q_items:
        for i, (s2, v2) in enumerate(pool):
            if s2 == sign and _close(v2, val):
                pool.pop(i)
                got += 1
                break
    return got


def _used_numbers(steps, splits):
    used = set()
    for lhs, _, rhs, _ in steps:
        used.update(_canon(x) for x in NUM_RE.findall(lhs))
        used.add(_canon(rhs))
    for a, b, c, _ in splits:
        used.update(_canon(x) for x in (a, b, c))
    return used


def chain_linked(steps):
    """相邻两条接不接得上：上一条结果出现在下一条左式里。

    接不上只说明"跳步或换序"，不等于算错，所以单独返回给调用方，不直接判失保。
    """
    broken = []
    for i in range(len(steps) - 1):
        prev = _canon(steps[i][2])
        if not _boundary_num(prev, steps[i + 1][0]):
            broken.append(i)
    return broken


def _runs(steps):
    """把等式按"上一条结果出现在下一条左边"切成链：返回 [[step, ...], ...]。

    论文的尺子是在**一条链**上算覆盖（chain_paths 里挑最长的那条），不是在整篇输出上累加。
    """
    runs, cur = [], []
    for s in steps:
        if cur and not _boundary_num(_canon(cur[-1][2]), s[0]):
            runs.append(cur)
            cur = []
        cur.append(s)
    if cur:
        runs.append(cur)
    return runs


def classify(rec):
    """四类：保真 / 漏项 / 失保 / 无算式。

    判的是**链覆盖**，不是算得对不对：题干每一项在输出里以同号出现过就算覆盖，
    覆盖满 = 保真。"保真 ≠ 对"——覆盖满的链里也可能算错，那由 `faith_bad` 单独数
    （论文 §3.3 就是这么分的：先判"算的是不是这道题"，再判"算对没有"）。
    """
    text = str(rec.get("out") or rec.get("pred") or "")
    steps = steps_of(text)
    splits = split_steps(text)
    if not steps and not splits:
        return "无算式"
    q_items = _q_items(rec.get("q"))
    if not q_items:
        # 题干里抠不出算式（文字题/无算式题干）：退回"数字是否都出现过"
        q_text = _ORDINAL_RE.sub("", str(rec.get("q") or ""))
        nums = set(_canon(n) for n in NUM_RE.findall(q_text))
        if not nums:
            return "无算式"
        used = _used_numbers(steps, splits)
        covered = len([n for n in nums if n in used])
        if covered >= len(nums):
            return "保真"
        return "漏项" if covered >= 2 else "失保"
    # 只取覆盖率最高的那条链（和 fidelity.py 的"挑最长链"一致）
    best = 0
    for run in _runs(steps):
        best = max(best, _covered(q_items, _out_items(run, splits)))
    if not steps:
        best = max(best, _covered(q_items, _out_items([], splits)))
    # 同号覆盖：覆盖满 → 保真；覆盖到 2 项以上 → 漏项（算了一半）；
    # 只覆盖 1 项或 0 项 → 失保（另起炉灶，改题了）。
    if best >= len(q_items):
        return "保真"
    if best >= 2:
        return "漏项"
    return "失保"


def steps_ok(rec):
    """这一条的每一步算得对不对（没有算式返回 None）。"""
    text = str(rec.get("out") or rec.get("pred") or "")
    steps = steps_of(text)
    splits = split_steps(text)
    if not steps and not splits:
        return None
    return all(ok for *_, ok in steps) and all(ok for *_, ok in splits)


def is_vertical(rec):
    """这一条是不是竖式/逐位写法：不在本尺子的适用域。"""
    t = str(rec.get("out") or "") + str(rec.get("q") or "")
    return any(h in t for h in VERTICAL_HINT)


# 一条连续的算式：至少一个运算符、两边都有数（括号和全角括号都认）
EXPR_RUN_RE = re.compile(
    r"[0-9][0-9\s\.\(\)（）]*(?:[+\-*/×÷][0-9\s\.\(\)（）]*[0-9])+")


def is_word_problem(q_text):
    """题干是不是应用题：数字散在文字里，凑不成一条算式。

    本尺子只对"左到右的加减链"有效（题面本身是一条算式）。GSM8K 那种
    "$80,000 … $50,000 … 150%" 把数字写在句子里，链天然是多段的，
    覆盖一定不满——这时候该判 na，不是判漏项。
    """
    s = str(q_text or "")
    nums = NUM_RE.findall(s)
    if len(nums) < 2:
        return False
    covered = 0
    for m in EXPR_RUN_RE.finditer(s):
        covered += len(NUM_RE.findall(m.group(0)))
    return covered < len(nums)


def fidelity_stats(records):
    """四类比例 + '含数且保真' + 适用域提示。

    竖式/逐位写法的记录单列 na，不计入四类——否则会被系统性地算成漏项。
    """
    cnt = {"保真": 0, "漏项": 0, "失保": 0, "无算式": 0}
    both = 0
    na = 0
    na_wp = 0                        # 应用题单列的 na（数字散在文字里，凑不成一条链）
    faith_bad = 0                    # 覆盖满了、但链里某一步算错（"保真 ≠ 对"）
    for r in records:
        if is_vertical(r):
            na += 1
            continue
        if is_word_problem(r.get("q")):
            na += 1
            na_wp += 1
            continue
        cat = classify(r)
        cnt[cat] += 1
        if cat == "保真" and steps_ok(r) is False:
            faith_bad += 1
        text = str(r.get("out") or r.get("pred") or "")
        gold = NUM_RE.findall(str(r.get("gold") or ""))
        if cat == "保真" and gold and all(_boundary_num(g, text) for g in gold):
            both += 1
    n = len(records) or 1
    na_rate = na / n * 100
    na_wp_rate = na_wp / n * 100
    dis = sum(1 for r in records
              if any(h in str(r.get("out") or r.get("pred") or "") for h in DISTRACT_HINT))
    dis_rate = dis / n * 100
    fid_n = max(cnt["保真"], 1)
    if dis_rate >= 20.0:
        domain_ok = False
        domain_note = ("%.0f%% 的输出里点了「忽略/无关」这类干扰项（%d 条）——"
                       "题面的无关数字本来就不该进链，覆盖一定不满，本尺子不适用"
                       % (dis_rate, dis))
    elif na_wp_rate >= 20.0:
        domain_ok = False
        domain_note = ("%.0f%% 的记录是应用题（%d 条）：题干的数字散在文字里、凑不成一条算式，"
                       "链天然分几段，覆盖一定不满——本尺子只对「左到右加减链」有效，"
                       "这些单列 na，别拿四类判对错" % (na_wp_rate, na_wp))
    elif na_rate >= 20.0:
        domain_ok = False
        domain_note = ("%.0f%% 的记录是竖式/逐位写法（%d 条），不在本尺子的适用域——"
                       "这些单列 na，别拿四类判对错" % (na_rate, na))
    else:
        domain_ok = True
        domain_note = ""
    return {
        "n": len(records),
        "fid": cnt["保真"], "miss": cnt["漏项"], "broken": cnt["失保"], "none": cnt["无算式"],
        "faith_bad": faith_bad,
        "faith_bad_rate": faith_bad / fid_n * 100,
        "na": na,
        "na_wp": na_wp,
        "distract": dis,
        "fid_rate": cnt["保真"] / n * 100,
        "none_rate": cnt["无算式"] / n * 100,
        "both_rate": both / n * 100,
        "domain_ok": domain_ok,
        "domain_note": domain_note,
    }
