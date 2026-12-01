# -*- coding: utf-8 -*-
"""算术题族：答案是一个整数，过程会写成 `a + b = c` 这种。

这是默认包，今天所有过程指标（算式率、方向率、首末位）都是为它写的。
换题族（代码、选择题、问答）就照 _template.py 另起一个，别改这份。
"""
import re

NAME = "arithmetic"
DESC = "算术：答案是整数，过程写成 a op b = c"
NUMERIC = True

NUM = re.compile(r"-?\d+(?:\.\d+)?")
EQ = re.compile(r"-?\d+\s*[+\-×*/÷]\s*-?\d+\s*[=＝]\s*-?\d+")


def last_number(text):
    xs = NUM.findall(text or "")
    return xs[-1] if xs else None


def intermediates(text, q):
    qnums = set(re.findall(r"\d+", str(q or "")))
    out = []
    for v in [float(x) for x in NUM.findall(text or "")]:
        if str(int(v)) in qnums or abs(v) >= 1e9:
            continue
        out.append(v)
    return out


def has_equation(text):
    return bool(EQ.search(text or ""))


def digits(pred, gold):
    a = str(pred or "").lstrip("-")
    b = str(gold or "").lstrip("-")
    if not a or not b:
        return (False, False, False)
    return (len(a) == len(b), a[:1] == b[:1], a[-1:] == b[-1:])
