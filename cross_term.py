# -*- coding: utf-8 -*-
"""cross_term.py — 算 peft `linear` 合并里那坨交叉项有多大。

不用加载模型，只读两个适配器的 safetensors，几秒钟。

peft 0.21 的 linear 合并（`add_weighted_adapter(..., combination_type="linear")`）做的是

    A_new = Σ_i sqrt(w_i · s_i) · A_i
    B_new = Σ_i sqrt(w_i · s_i) · B_i          s_i = lora_alpha_i / r_i

前向时现算 B_new @ A_new，展开是

    Σ_i  w_i s_i B_i A_i                      ← "你想要的"加权和（= 物化合并）
  + Σ_{i≠j} sqrt(w_i s_i) sqrt(w_j s_j) B_i A_j   ← 交叉项，物化合并里没有

本脚本量第三项相对第一项的大小。比例大不代表分数一定掉（掉不掉看模型在不在模式边界上），
但它说明「这条路径合出来的模型，跟权重和不是同一个」。

用法：
    python cross_term.py --adapters lora-a,lora-b --weights 0.82,0.18
    python cross_term.py --adapters lora-a,lora-b --scan 0.05 1.00 --json out.json
"""
import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file


def load_adapter(path):
    cfg = json.load(open(os.path.join(path, "adapter_config.json"), encoding="utf-8"))
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd if ".lora_A.weight" in k})
    return {"path": path, "scaling": cfg["lora_alpha"] / cfg["r"],
            "sd": sd, "mods": mods}


def ratio_for(ads, weights, mods=None):
    """返回 (平均比例, 最大比例, 模块数)。比例 = ||交叉项||_F / ||加权和||_F。"""
    mods = mods or ads[0]["mods"]
    vals = []
    for m in mods:
        As = [a["sd"][m + ".lora_A.weight"].float() for a in ads]
        Bs = [a["sd"][m + ".lora_B.weight"].float() for a in ads]
        target = torch.zeros(Bs[0].shape[0], As[0].shape[1])
        cross = torch.zeros_like(target)
        for i, a in enumerate(ads):
            target += (Bs[i] @ As[i]) * (weights[i] * a["scaling"])
            for j, b in enumerate(ads):
                if i == j:
                    continue
                cross += math.sqrt(weights[i] * a["scaling"]) * \
                         math.sqrt(weights[j] * b["scaling"]) * (Bs[i] @ As[j])
        tn = target.norm().item()
        if tn > 0:
            vals.append(cross.norm().item() / tn)
    if not vals:
        return float("nan"), float("nan"), 0
    return sum(vals) / len(vals), max(vals), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True, help="逗号分隔的两个适配器目录")
    ap.add_argument("--weights", default="0.82,0.18", help="跟 --adapters 对应的权重")
    ap.add_argument("--scan", nargs=3, type=float, metavar=("LO", "HI", "STEP"),
                    help="扫权重：固定第一个为 1-w，第二个为 w")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    paths = [x.strip() for x in a.adapters.split(",") if x.strip()]
    if len(paths) != 2:
        sys.exit("需要两个适配器")
    ads = [load_adapter(p) for p in paths]
    if ads[0]["mods"] != ads[1]["mods"]:
        sys.exit("两个适配器的 target module 集合不一致")

    rows = []
    if a.scan:
        lo, hi, st = a.scan
        w = lo
        while w <= hi + 1e-9:
            mean, mx, n = ratio_for(ads, [1 - w, w])
            rows.append({"w": round(w, 3), "ratio_mean": round(mean, 4),
                         "ratio_max": round(mx, 4), "modules": n})
            w += st
    else:
        weights = [float(x) for x in a.weights.split(",")]
        mean, mx, n = ratio_for(ads, weights)
        rows.append({"w": weights[1], "ratio_mean": round(mean, 4),
                     "ratio_max": round(mx, 4), "modules": n})

    print("modules: %d" % rows[0]["modules"])
    print("%6s  %10s  %10s" % ("w", "mean", "max"))
    for r in rows:
        print("%6.3f  %10.4f  %10.4f" % (r["w"], r["ratio_mean"], r["ratio_max"]))
    if a.json:
        json.dump({"adapters": paths, "rows": rows}, open(a.json, "w", encoding="utf-8"), indent=2)
        print("\nwrote %s" % a.json)


if __name__ == "__main__":
    main()
