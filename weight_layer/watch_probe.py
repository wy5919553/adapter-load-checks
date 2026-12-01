# -*- coding: utf-8 -*-
"""watch_probe —— 跑完之后顺手探一下：这批结果有没有"看着正常其实不对劲"的地方。

它不下结论、不改分数，只做几件便宜的硬检查；有问题就在结果旁边留一个
`<结果>.warn` 文件（里面写原因），没问题就不留。

查的东西：
  1. 空输出        生成文本为空的条目（空 prompt / 截断 / 模型哑了）
  2. 无中间值      既没有算式、也没有可分步数字的条目占比（过程指标失效）
  3. 方向异常      有中间值但方向率明显偏低（在朝反方向走）
  4. 真值缺失      gold 抽不出来，判分本身可能不准

  python watch_probe.py eval-reason_v6-*.json
  python watch_probe.py --quiet file.json       # 只写 .warn，不打印
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NUM = re.compile(r"-?\d+(?:\.\d+)?")
CALIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines", "calibration.json")


def _direction_threshold(default=0.58):
    try:
        return float(json.load(open(CALIB, encoding="utf-8"))["direction_threshold"])
    except Exception:
        return default
QNUM = re.compile(r"\d+")


def numbers(text):
    return [float(x) for x in NUM.findall(text or "")]


ANSWER_KEYS = ("截断率", "全错", "空输出", "gold")


def layer_of(w):
    return "答案层" if any(k in w for k in ANSWER_KEYS) else "过程层"


def check(path, max_new=256, pack="arithmetic"):
    import metrics
    P = metrics.get(pack)
    _numeric = bool(getattr(P, "NUMERIC", True)) if P else True
    d = json.load(open(path, encoding="utf-8"))
    det = d.get("details") or []
    n = len(det)
    if not n:
        return {"warn": ["没有逐条结果（details 为空）"]}
    if not any("out" in x for x in det):
        return {"warn": [], "note": "旧格式：没存原始输出，过程指标无法评估（不是错，只是查不了）",
                "acc": d.get("acc"), "n": n, "empty": 0, "nomid": 0, "steps": 0}
    empty = 0
    nomid = 0
    down = up = 0
    nogold = 0
    for it in det:
        out = str(it.get("out") or "")
        gold_s = str(it.get("gold") or "")
        if not out.strip():
            empty += 1
            continue
        m = NUM.search(gold_s.replace(",", ""))
        if not m:
            if _numeric:
                nogold += 1
            continue
        gold = float(m.group(0))
        qnums = set(QNUM.findall(str(it.get("q") or "")))
        seq = P.intermediates(out, it.get("q") or "") if P else []
        if len(seq) < 2:
            nomid += 1
            continue
        prev = abs(seq[0] - gold)
        for v in seq[1:]:
            cur = abs(v - gold)
            if cur <= prev + 1e-9:
                down += 1
            else:
                up += 1
            prev = cur

    # 首末位：错答是"接近"还是"离谱"——末位对得上说明错在高位/进位
    _wrong = _len = _first = _last = 0
    for it in det:
        if it.get("ok"):
            continue
        gm = NUM.search(str(it.get("gold") or ""))
        if not gm:
            continue
        _wrong += 1
        gold_s = gm.group(0)
        _fn = getattr(P, "answer", None) or P.last_number
        outs = [_fn(str(it.get("out") or ""))] if P else []
        if not outs:
            continue
        pred = outs[-1]
        if pred is None:
            continue
        _sl, _sf, _sla = P.digits(pred, gold_s) if P else (False, False, False)
        _len += _sl
        _first += _sf
        _last += _sla
    warns = []
    if not _numeric:
        _noans = sum(1 for it in det if (getattr(P, "answer", None) and P.answer(str(it.get("out") or "")) is None))
        if _noans / n > 0.2:
            warns.append("没写答案行 %d/%d" % (_noans, n))
    ANSWER_KEYS = ("截断率", "全错", "空输出", "gold")

    def _layer(w):
        return "答案层" if any(k in w for k in ANSWER_KEYS) else "过程层"
    if empty / n > 0.05:
        warns.append("空输出 %d/%d" % (empty, n))
    notes = []
    if (d.get("trunc_rate") or 0) > 0.1:
        warns.append("截断率 %.0f%%（max_new 太小，分数不可用）" % (d["trunc_rate"] * 100))
    if (d.get("acc") or 0) == 0 and n >= 10:
        warns.append("全错（%d 条里一条没对，先查是不是截断/没装好）" % n)
    if nomid / n > 0.5:
        # 这条不是问题、是限制：干净格也可能整批不写过程，所以只记不报警
        notes.append("无中间值 %d/%d（过程指标在这一格不可评）" % (nomid, n))
    steps = down + up
    _thr = _direction_threshold()
    if steps and down / steps < _thr:
        warns.append("方向率偏低 %.2f（%d 步，阈值 %.2f 来自基准）" % (down / steps, steps, _thr))
    if _numeric and nogold / n > 0.05:
        warns.append("gold 抽不出 %d/%d（判分可能不准）" % (nogold, n))
    return {"warn": warns, "note": "；".join(notes), "acc": d.get("acc"), "n": n,
            "wrong": _wrong, "same_len": _len, "first_digit": _first, "last_digit": _last,
            "empty": empty, "nomid": nomid, "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--pack", default="arithmetic", help="题族的指标包（metrics/ 下）")
    a = ap.parse_args()

    paths = []
    for f in a.files:
        paths.extend(sorted(glob.glob(f)) if any(ch in f for ch in "*?") else [f])

    bad = 0
    failed = 0
    for p in paths:
        try:
            r = check(p, pack=a.pack)
        except Exception as e:
            failed += 1
            print("跳过 %s：%s" % (os.path.basename(p), e))
            continue
        warns = r.get("warn") or []
        if warns:
            bad += 1
            wp = p + ".warn"
            with open(wp, "w", encoding="utf-8") as fh:
                fh.write("acc=%s n=%s\n" % (r.get("acc"), r.get("n")))
                _ans = [w for w in warns if "答案层" == layer_of(w)]
                _proc = [w for w in warns if "过程层" == layer_of(w)]
                if _ans:
                    fh.write("[答案层] 分数本身不可信：\n")
                    for w in _ans:
                        fh.write("  - " + w + "\n")
                if _proc:
                    fh.write("[过程层] 分数可用，但过程有异常：\n")
                    for w in _proc:
                        fh.write("  - " + w + "\n")
            if not a.quiet:
                print("%-46s acc=%.3f  ⚠ %s" % (os.path.basename(p)[:46], r.get("acc") or 0, "；".join(warns)))
        elif not a.quiet:
            print("%-46s acc=%.3f  正常" % (os.path.basename(p)[:46], r.get("acc") or 0))
    if not a.quiet:
        print("\n[包 %s] %d 份结果里有 %d 份留了 .warn（%d 份没读成）" % (a.pack, len(paths), bad, failed))
    if failed and failed == len(paths):
        print("!! 全部没读成——这不是没问题，是检查器自己坏了")
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
