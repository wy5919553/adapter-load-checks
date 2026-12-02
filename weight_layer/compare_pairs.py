# -*- coding: utf-8 -*-
"""不用解码，先算三样“对的性质”，看哪一样能区分脆弱/耐受的适配器对。

    python compare_pairs.py lora-vs1-r,lora-vs1-k lora-vs3-r,lora-vs3-k ...

每对算：
  cross/clean  交叉项范数 / 干净项范数（中位与均值）
  angle        两支列空间最大主角度（中位，度）
  eff_rank     干净增量的有效秩（90% 能量）
  norm         干净增量的 Frobenius 范数中位
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W_R, W_K = 0.82, 0.18


def load(a):
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(a, "adapter_config.json"), encoding="utf-8"))
    return load_file(os.path.join(a, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


def eff_rank(s, frac=0.9):
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, frac) + 1)


def angles(A, B):
    """整组主角度（度），返回排序后的数组：第 i 个是第 i 小的角。"""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    c = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.array([math.degrees(math.acos(float(np.clip(x, -1.0, 1.0)))) for x in c])


def probe(pair):
    a, b = pair.split(",")
    sd_r, sc_r = load(a)
    sd_k, sc_k = load(b)
    q = math.sqrt(W_R * sc_r * W_K * sc_k)
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    ratios, angs, effs, norms = [], [], [], []
    for m in mods:
        Ar = sd_r[m + ".lora_A.weight"].float().numpy()
        Br = sd_r[m + ".lora_B.weight"].float().numpy()
        Ak = sd_k[m + ".lora_A.weight"].float().numpy()
        Bk = sd_k[m + ".lora_B.weight"].float().numpy()
        clean = W_R * sc_r * (Br @ Ar) + W_K * sc_k * (Bk @ Ak)
        cross = q * (Br @ Ak + Bk @ Ar)
        ratios.append(np.linalg.norm(cross) / max(np.linalg.norm(clean), 1e-12))
        aa = np.sort(angles(Br, Bk))
        angs.append(aa)
        effs.append(eff_rank(np.linalg.svd(clean, compute_uv=False)))
        norms.append(np.linalg.norm(clean))
    per_mod = [len([x for x in aa if x < 45]) for aa in angs]   # 每个模块有几个"半交"角
    mins = [float(aa[0]) for aa in angs]
    return {
        "pair": pair.replace("lora-", ""),
        "cross_median": float(np.median(ratios)),
        "angle_min_median": float(np.median(mins)),
        "angle_min_p10": float(np.percentile(mins, 10)),
        "n_lt45_median": float(np.median(per_mod)),
        "n_lt45_mean": float(np.mean(per_mod)),
        "eff_rank_mean": float(np.mean(effs)),
        "norm_median": float(np.median(norms)),
        "mods": len(mods),
    }


def main():
    pairs = sys.argv[1:]
    if not pairs:
        pairs = ["lora-vs1-r,lora-vs1-k", "lora-vs3-r,lora-vs3-k"]
    print("%-14s %11s %11s %9s %11s %9s" % (
        "pair", "cross/clean", "min_angle", "min_p10", "n(<45deg)", "eff_rank"))
    for p in pairs:
        r = probe(p)
        print("%-14s %11.3f %11.1f %9.1f %11.1f %9.1f" % (
            r["pair"], r["cross_median"], r["angle_min_median"], r["angle_min_p10"],
            r["n_lt45_mean"], r["eff_rank_mean"]))


if __name__ == "__main__":
    main()
