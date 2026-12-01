# -*- coding: utf-8 -*-
"""在增量上量秩：干净和 vs 加交叉，谱形状和有效秩差多少。底座不参与。"""
import json, math
from safetensors.torch import load_file
import numpy as np

def load(a):
    cfg = json.load(open(a + "/adapter_config.json", encoding="utf-8"))
    return load_file(a + "/adapter_model.safetensors"), cfg["lora_alpha"]/cfg["r"]

sdr, scr = load("lora-vs1-r"); sdk, sck = load("lora-vs1-k")
mods = sorted({k.split(".lora_A.weight")[0] for k in sdr if ".lora_A.weight" in k})
W_R, W_K = 0.82, 0.18
q = math.sqrt(W_R*scr*W_K*sck)

def eff_rank(s, frac=0.9):
    c = np.cumsum(s**2) / np.sum(s**2)
    return int(np.searchsorted(c, frac) + 1)

rows = {"clean":[], "dm":[], "s2":[]}
top_r = {"clean":[], "dm":[]}
for m in mods:
    Ar = sdr[m+".lora_A.weight"].float(); Br = sdr[m+".lora_B.weight"].float()
    Ak = sdk[m+".lora_A.weight"].float(); Bk = sdk[m+".lora_B.weight"].float()
    R = Br@Ar; K = Bk@Ak
    clean = W_R*scr*R + W_K*sck*K
    cross = q*(Br@Ak + Bk@Ar)
    for name, D in (("clean", clean), ("dm", clean + cross), ("s2", clean + 2*cross)):
        s = np.linalg.svd(D.numpy(), compute_uv=False)
        rows[name].append((int((s > 1e-6*s[0]).sum()), eff_rank(s), s[0], s))
    # 后 r 维占多少能量（干净和：两个分支各 r 维，看第二支是不是真的占着一半）
    s_cl = np.linalg.svd(clean.numpy(), compute_uv=False)
    s_dm = np.linalg.svd((clean+cross).numpy(), compute_uv=False)
    r = sdr[m+".lora_A.weight"].shape[0]
    top_r["clean"].append(s_cl[:r].var() if False else (s_cl[:r]**2).sum()/(s_cl**2).sum())
    top_r["dm"].append((s_dm[:r]**2).sum()/(s_dm**2).sum())

for name in rows:
    ranks = [x[0] for x in rows[name]]
    efrs  = [x[1] for x in rows[name]]
    print("%-6s 名义秩 中位 %d  有效秩90%% 中位 %d（均值 %.1f）" % (name, int(np.median(ranks)), int(np.median(efrs)), np.mean(efrs)))
print()
print("前 r 维占能量：干净和 %.3f  加交叉 %.3f" % (np.mean(top_r["clean"]), np.mean(top_r["dm"])))
print("2r =", 2*sdr[m+".lora_A.weight"].shape[0])
