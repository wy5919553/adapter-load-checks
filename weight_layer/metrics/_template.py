# -*- coding: utf-8 -*-
"""空白指标包：复制改名（不要下划线开头），填完就是一个新题族。

要填四个函数，缺一个那个指标就跳过：

    last_number(text)            输出里的"最后一个数"，当答案用
    intermediates(text, q)       中间值序列（要排除题面里本来就有的数）
    has_equation(text)           有没有写出算式
    digits(pred, gold)           (长度同?, 首位同?, 末位同?)

例子（选择题）：
    last_number -> 抽最后一个选项字母
    intermediates -> []
    has_equation -> False
    digits -> (False, 选项是否相同, False)
"""
import re

NAME = "CHANGE_ME"
DESC = "一句话：这个题族的输出长什么样"


# def last_number(text):
#     xs = re.findall(r"\d+", text or "")
#     return xs[-1] if xs else None


# def intermediates(text, q):
#     return []


# def has_equation(text):
#     return False


# def digits(pred, gold):
#     a = str(pred or "")
#     b = str(gold or "")
#     return (len(a) == len(b), a[:1] == b[:1], a[-1:] == b[-1:])
