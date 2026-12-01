# -*- coding: utf-8 -*-
"""题族专用的"指标包"。

每个题族一个 .py，声明怎么从输出里抽答案、抽中间值、怎么判首末位。
工具层（watch_probe / process_check / direction_metric）只调这些函数，不写死任何题族假设。

一个包需要提供：

    NAME  = "arithmetic"         命令行 --pack 里用
    DESC  = "一句话：这个题族是什么形态"
    def last_number(text) -> str | None       输出里的"最后一个数"（当答案用）
    def intermediates(text, q) -> list[float] 中间值序列（去掉题面里本来就有的数）
    def has_equation(text) -> bool            有没有写出 a op b = c
    def digits(pred, gold) -> (长度同?, 首位同?, 末位同?)

下划线开头的文件不当包加载（模板用）。
"""
import importlib
import os
import pkgutil

HERE = os.path.dirname(os.path.abspath(__file__))


def load_all():
    found = {}
    for m in pkgutil.iter_modules([HERE]):
        if m.name.startswith("_"):
            continue
        mod = importlib.import_module("%s.%s" % (__name__, m.name))
        name = getattr(mod, "NAME", None)
        if name:
            found[name] = mod
    return found


def get(name):
    return load_all().get(name)
