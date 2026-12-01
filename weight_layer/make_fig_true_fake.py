# -*- coding: utf-8 -*-
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False
from safetensors.torch import load_file

def load(a):
    cfg = json.load(open(a + "/adapter_config.json", encoding="utf-8"))
    return load_file(a + "/adapter_model.safetensors"), cfg["lora_alpha"]/cfg["r"]

sdr, scr = load("lora-vs1-r"); sdk, sck = load("lora-vs1-k")
mods = sorted({k.split(".lora_A.weight")[0] for k in sdr if ".lora_A.weight" in k})
W_R, W_K = 0.82, 0.18
q = math.sqrt(W_R*scr*W_K*sck)
K = 48
spec_clean, spec_dm = [], []
for m in mods:
    Ar=sdr[m+".lora_A.weight"].float(); Br=sdr[m+".lora_B.weight"].float()
    Ak=sdk[m+".lora_A.weight"].float(); Bk=sdk[m+".lora_B.weight"].float()
    R=Br@Ar; Kk=Bk@Ak
    clean = W_R*scr*R + W_K*sck*Kk
    cross = q*(Br@Ak + Bk@Ar)
    for D, acc in ((clean, spec_clean), ((clean+cross), spec_dm)):
        s = np.linalg.svd(D.numpy(), compute_uv=False)[:K]
        acc.append(s / s[0])
sc, sd = np.array(spec_clean).mean(0), np.array(spec_dm).mean(0)
xs = np.arange(1, K+1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios":[1.5,1]})
ax1.semilogy(xs, sc, "o-", ms=3, lw=1.8, color="#1f77b4", label="真秩：干净加权（0.82 / 0.18）")
ax1.semilogy(xs, sd, "s-", ms=3, lw=1.8, color="#d62728", label="伪秩：加满交叉项（DM）")
ax1.axvline(16, color="gray", ls="--", lw=1)
ax1.axvline(32, color="gray", ls="--", lw=1)
ax1.text(16.4, 0.6, "r = 16", color="gray", fontsize=10)
ax1.text(32.4, 0.6, "2r = 32", color="gray", fontsize=10)
ax1.set_xlabel("奇异值序号")
ax1.set_ylabel("σi / σ1（对数）")
ax1.set_title("增量 ΔW 的谱：真秩 32 维 vs 伪秩塌成 16 维", fontsize=12)
ax1.legend(fontsize=10, loc="lower left")
ax1.grid(alpha=0.25)

labels = ["准确率", "步骤率", "裸数字率"]
groups = [
    ("真：干净加权 0.82/0.18", [96.7, 100, 0],  "#1f77b4"),
    ("同范数、无交叉（幅度对照）", [84.2, 45, 51], "#ff9f40"),
    ("伪：加满交叉项（DM）",     [77.0, 31, 50], "#d62728"),
]
x = np.arange(3); w = 0.26
for i, (lab, vals, col) in enumerate(groups):
    bs = ax2.bar(x + (i-1)*w, vals, w, color=col, label=lab)
    for b in bs:
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+2, "%.0f" % b.get_height(), ha="center", fontsize=8)
ax2.set_xticks(x); ax2.set_xticklabels(labels)
ax2.set_ylim(0, 112)
ax2.set_title("行为：去掉幅度之后，交叉项只剩 7 点", fontsize=12)
ax2.legend(fontsize=8, loc="upper right")
ax2.grid(axis="y", alpha=0.25)

plt.suptitle("0.5B / sys 题面 / k=0.18 / 120 条 / seed 均值", fontsize=10, color="#555")
plt.tight_layout()
out = r"C:\Users\lenovo\.dsh\profiles\desktop\shots\真伪秩对比-20261201.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=160, bbox_inches="tight")
print("saved", out)
