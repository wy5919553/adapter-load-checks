# -*- coding: utf-8 -*-
"""在增量上量秩：干净和 vs 加交叉，谱形状和有效秩差多少。底座不参与。

三种用法：

1) 只看干净和与因子级合并（原来的用法，输出三行）
    python rank_probe.py

2) 扫交叉项剂量，看名义秩怎么跟着掉（这是门禁要用的曲线）
    python rank_probe.py --cross_s 0 0.25 0.5 0.75 1 1.5 2

3) 直接读一份已经物化好的权重快照，跟基座做差
    python rank_probe.py --model merged-ab-s1 --base models/qwen2.5-0.5b

外加：两支子空间的主角度（伪秩的另一个读数，名义秩饱和时用它分"挤在一起"和"只有一支"）。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W_R, W_K = 0.82, 0.18


def load_sd(path):
    from safetensors.torch import load_file
    return load_file(path)


def load_adapter(a):
    cfg = json.load(open(os.path.join(a, "adapter_config.json"), encoding="utf-8"))
    return load_sd(os.path.join(a, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"], cfg["r"]


def eff_rank(s, frac=0.9):
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, frac) + 1)


def nominal_rank(s):
    return int((s > 1e-6 * s[0]).sum())


def principal_angle(A, B):
    """两支列空间的最大主角度（度）。0 = 完全重合，90 = 正交。"""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    c = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return math.degrees(math.acos(float(np.clip(c.min(), -1.0, 1.0))))


def probe_adapters(sd_r, sd_k, sc_r, sc_k, cross_s, w_r=W_R, w_k=W_K):
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    rows = []
    q = math.sqrt(w_r * sc_r * w_k * sc_k)
    for m in mods:
        Ar = sd_r[m + ".lora_A.weight"].float().numpy()
        Br = sd_r[m + ".lora_B.weight"].float().numpy()
        Ak = sd_k[m + ".lora_A.weight"].float().numpy()
        Bk = sd_k[m + ".lora_B.weight"].float().numpy()
        clean = w_r * sc_r * (Br @ Ar) + w_k * sc_k * (Bk @ Ak)
        cross = q * (Br @ Ak + Bk @ Ar)
        D = clean + cross_s * cross
        s = np.linalg.svd(D, compute_uv=False)
        rows.append({
            "module": m,
            "nominal": nominal_rank(s),
            "eff": eff_rank(s),
            "angle": principal_angle(Br, Bk),
            "cross_ratio": float(np.linalg.norm(cross) / max(np.linalg.norm(clean), 1e-12)),
            "top": float(s[0]),
            "top_r_energy": float((s[:sd_r[m + '.lora_A.weight'].shape[0]] ** 2).sum() / (s ** 2).sum()),
        })
    return rows


def summarize(rows, label=""):
    nom = [r["nominal"] for r in rows]
    eff = [r["eff"] for r in rows]
    ang = [r["angle"] for r in rows]
    cr = [r["cross_ratio"] for r in rows]
    return {
        "label": label,
        "nominal_median": float(np.median(nom)),
        "nominal_p10": float(np.percentile(nom, 10)),
        "eff_mean": float(np.mean(eff)),
        "angle_median": float(np.median(ang)),
        "angle_max": float(np.max(ang)),
        "cross_ratio_median": float(np.median(cr)),
    }


def load_model_state(path):
    from safetensors.torch import load_file
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        shards = sorted(set(json.load(open(idx, encoding="utf-8"))["weight_map"].values()))
        sd = {}
        for sh in shards:
            sd.update(load_file(os.path.join(path, sh)))
        return sd
    return load_file(os.path.join(path, "model.safetensors"))


def probe_model(model_dir, base_dir):
    """任意权重快照：改过的模块 = 和基座有差别的；对每个改过的模块量秩。

    注意：bf16 存盘的取整噪声会填满谱，按 1e-6 的阈值量出来是满秩（896）。所以这里报一组
    相对阈值下的名义秩，并给出噪声底（最小 10% 奇异值的中位），让人看得见分辨率在哪。
    """
    st_model = load_model_state(model_dir)
    st_base = load_model_state(base_dir)
    rows = []
    for k, v in st_model.items():
        if k not in st_base or v.shape != st_base[k].shape or v.dim() != 2:
            continue
        d = v.float() - st_base[k].float()
        if d.abs().max().item() == 0:
            continue
        s = np.linalg.svd(d.numpy(), compute_uv=False)
        rows.append({"module": k, "sv": s, "top": float(s[0])})
    return rows


def rank_table(rows, thrs):
    """每个相对阈值下的名义秩中位。"""
    out = []
    for t in thrs:
        vals = [int((r["sv"] > t * r["sv"][0]).sum()) for r in rows]
        out.append((t, float(np.median(vals)), int(np.percentile(vals, 10))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="lora-vs1-r,lora-vs1-k")
    ap.add_argument("--weights", default="%.2f,%.2f" % (W_R, W_K))
    ap.add_argument("--cross_s", nargs="*", type=float, default=None,
                    help="扫这些交叉项剂量；不给就跑干净和/因子级两行")
    ap.add_argument("--model", default="", help="改成读一份物化权重快照")
    ap.add_argument("--base", default="", help="配 --model 用的基座目录")
    a = ap.parse_args()

    if a.model:
        base = a.base or os.path.join(HERE, "models", "qwen2.5-0.5b")
        if not os.path.isdir(base):
            sys.exit("--model 模式需要 --base 指向基座目录")
        rows = probe_model(a.model, base)
        if not rows:
            print("没有改动过的 2D 张量——这不是同一份权重，或者根本没合并")
            return 1
        print("%s：改动模块 %d" % (os.path.basename(a.model.rstrip("\\/")), len(rows)))
        print("%10s %12s %10s" % ("相对阈值", "名义秩中位", "p10"))
        for t, med, p10 in rank_table(rows, (1e-2, 1e-3, 1e-4)):
            print("%10.0e %12d %10d" % (t, med, p10))
        noise = float(np.median([np.median(r["sv"][-max(1, len(r["sv"]) // 10):]) /
                                 max(r["sv"][0], 1e-12) for r in rows]))
        print("\n噪声底（最小 10%% 奇异值 / 最大）：%.2e —— 低于这个数的都该当舍入噪声看" % noise)
        print("bf16 快照上量秩：噪声会填满谱，读 1e-3 那一行，别读 1e-6")
        return 0

    names = a.adapters.split(",")
    sds = [load_adapter(n) for n in names]
    if len(sds) != 2:
        sys.exit("需要正好两个适配器（-r 和 -k）")
    (sd_r, sc_r, r), (sd_k, sc_k, _) = sds
    w = [float(x) for x in a.weights.split(",")]

    if not a.cross_s:
        clean_rows = probe_adapters(sd_r, sd_k, sc_r, sc_k, 0.0, w[0], w[1])
        dm_rows = probe_adapters(sd_r, sd_k, sc_r, sc_k, 1.0, w[0], w[1])
        for name, rr in (("clean", clean_rows), ("dm", dm_rows)):
            nom = [x["nominal"] for x in rr]
            ef = [x["eff"] for x in rr]
            print("%-6s 名义秩 中位 %d  有效秩90%% 中位 %d（均值 %.1f）" % (
                name, int(np.median(nom)), int(np.median(ef)), np.mean(ef)))
        print()
        print("前 r 维占能量：干净和 %.3f  加交叉 %.3f" % (
            np.mean([x["top_r_energy"] for x in clean_rows]),
            np.mean([x["top_r_energy"] for x in dm_rows])))
        print("2r =", 2 * r)
        return 0

    print("%8s %10s %10s %12s %14s" % ("cross_s", "名义秩中位", "名义秩p10", "有效秩均值", "主角度中位(度)"))
    last = None
    for s in a.cross_s:
        rows = probe_adapters(sd_r, sd_k, sc_r, sc_k, s, w[0], w[1])
        last = summarize(rows, "s=%.2f" % s)
        print("%8.2f %10d %10d %12.1f %14.1f" % (
            s, last["nominal_median"], last["nominal_p10"], last["eff_mean"], last["angle_median"]))
    if last:
        print("\n主角度中位 %.1f 度、最大 %.1f 度（两支列空间越正交，交叉项越小）" % (
            last["angle_median"], last["angle_max"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
