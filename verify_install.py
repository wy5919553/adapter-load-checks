# -*- coding: utf-8 -*-
"""装法检查：拿「未装」的 base 输出当参照，跟装上之后的输出比。

装法坏（第二个 adapter 的 B 停在零）时，装上之后的输出会和 base 几乎一样。
用法：
    python verify_install.py <base.json> <mounted.json> [--thresh 0.9]
"""
import json, sys, os


def load(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    if len(sys.argv) < 3:
        print("用法: python verify_install.py <base.json> <mounted.json> [--thresh 0.9]")
        return 2
    base = load(sys.argv[1])
    mount = load(sys.argv[2])
    thresh = 0.9
    if "--thresh" in sys.argv:
        thresh = float(sys.argv[sys.argv.index("--thresh") + 1])

    b = {x.get("q_full", x.get("q", "")): x.get("out", "") for x in base.get("details", [])}
    m = {x.get("q_full", x.get("q", "")): x.get("out", "") for x in mount.get("details", [])}
    common = [q for q in b if q in m]
    if not common:
        print("!! 两份结果没有可对齐的题（q_full 不同），没法比")
        return 2
    same = sum(1 for q in common if b[q] == m[q])
    rate = same / len(common)
    print("common=%d same=%d rate=%.3f  base_acc=%s mount_acc=%s"
          % (len(common), same, rate, base.get("acc"), mount.get("acc")))
    if rate >= thresh:
        print("!! 装上之后，%.1f%% 的输出和未装一样——装法可疑（adapter 可能没进去），"
              "看 eval json 里的 lint 字段" % (rate * 100))
        return 1
    print("OK 装上之后输出明显变了（不变率 %.1f%% < %.0f%%），装法有作用" % (rate * 100, thresh * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
