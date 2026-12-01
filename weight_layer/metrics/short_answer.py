# -*- coding: utf-8 -*-
"""短答案题族（知识问答）：最后一行写「答案：<文本>」，答案是词/符号，不是数。

和算术包的区别：没有中间值、没有算式，能看的只有"给没给答案"和"答案对不对"。
这也是个例子：不是每个题族都有"过程"可看，硬套算术的指标只会得到一堆零。
"""
import re

NAME = "short_answer"
DESC = "知识问答：最后一行 答案：<文本>，答案是词或符号"
NUMERIC = False

ANS = re.compile(r"答案[:：]\s*([^\n]+)")


def answer(text):
    m = ANS.search(text or "")
    if not m:
        return None
    v = m.group(1).strip().strip("。．.，, ")
    return v or None


def last_number(text):
    """给只认数字的老接口用：答案不是数字就返回 None。"""
    a = answer(text)
    if a is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", a)
    return m.group(0) if m else None


def intermediates(text, q):
    return []


def has_equation(text):
    return False


def digits(pred, gold):
    """这里不判首末位，只判"答案是否同形"（长度、首字符、末字符）。"""
    a = str(pred or "").strip().lower()
    b = str(gold or "").strip().lower()
    if not a or not b:
        return (False, False, False)
    return (len(a) == len(b), a[:1] == b[:1], a[-1:] == b[-1:])

def _norm(s):
    """把"答案：Co"和"Co"统一成同一个东西。"""
    s = str(s or "").strip()
    s = re.sub(r"^答案[:：]\s*", "", s)
    return s.strip().strip("。．.，, ").lower()


def judge(out, gold):
    """判分：抽答案行，去掉"答案："前缀，忽略大小写与首尾标点，整串比对。"""
    a = answer(out)
    if a is None:
        return None, False
    return a, _norm(a) == _norm(gold)