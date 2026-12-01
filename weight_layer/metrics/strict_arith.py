# -*- coding: utf-8 -*-
"""算术（严格版）：只认"答案："那一行里的数。

和 arithmetic 的区别：那个取输出里最后一个数，这个只认显式的答案行。
两者在同一批数据上会给出不同的数——用来验证"换包就换尺子"这件事是真的。
"""
import re

NAME = "strict_arith"
DESC = "算术（严格）：只认『答案：』那一行里的数字"
NUMERIC = True

NUM = re.compile(r"-?\d+(?:\.\d+)?")
EQ = re.compile(r"-?\d+\s*[+\-×*/÷]\s*-?\d+\s*[=＝]\s*-?\d+")
ANS = re.compile(r"答案[:：]\s*([^\n]*)")


def last_number(text):
    m = ANS.search(text or "")
    if not m:
        return None
    xs = NUM.findall(m.group(1))
    return xs[-1] if xs else None


def intermediates(text, q):
    qnums = set(re.findall(r"\d+", str(q or "")))
    return [float(x) for x in NUM.findall(text or "")
            if str(int(float(x))) not in qnums and abs(float(x)) < 1e9]


def has_equation(text):
    return bool(EQ.search(text or ""))


def digits(pred, gold):
    a = str(pred or "").lstrip("-")
    b = str(gold or "").lstrip("-")
    if not a or not b:
        return (False, False, False)
    return (len(a) == len(b), a[:1] == b[:1], a[-1:] == b[-1:])
