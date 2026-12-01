# -*- coding: utf-8 -*-
"""流动 LoRA：把 k 个适配器顺序乘上去，物化成一份权重。

    W_eff = (I + Δ_k) … (I + Δ_1) · W        Δ_i = (α_i/r_i)·B_i A_i

这是"流动"的数学形态：每个新适配器乘在当前权重上，而不是加到旁边。
和加法装置的差别就在这儿——加法是 W + ΣΔ_i，项与项之间没有耦合；
乘法展开是 W + Σ Δ_i W + Σ_{i<j} Δ_jΔ_i W + …，高阶项由顺序决定，系数全被钉死。

秩：每一项都是 Δ·(…)·W，秩 ≤ r，所以总共 ≤ k·r，不会像因子级相加那样塌回 r。

用法：
    python materialize_chain.py --adapters lora-vs1-r,lora-vs1-k,lora-vs3-r --out ../…/merged-chain3
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_BASE = os.path.join(HERE, "models", "qwen2.5-0.5b")
MODEL = os.environ.get("BASE_MODEL") or (_LOCAL_BASE if os.path.isdir(_LOCAL_BASE) else "Qwen/Qwen2.5-0.5B-Instruct")


def load_adapter(a):
    cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
    return load_file(os.path.join(HERE, a, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True, help="按作用顺序，逗号分隔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="每个 Δ 再乘一个总系数")
    a = ap.parse_args()

    names = a.adapters.split(",")
    sds = [load_adapter(n) for n in names]
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                 trust_remote_code=True)
    mods = sorted({k.split(".lora_A.weight")[0] for k in sds[0][0] if ".lora_A.weight" in k})

    with torch.no_grad():
        square = 0
        skipped = 0
        for m in mods:
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            W = sub.weight.data.float()                      # [H_out, H_in]
            if W.shape[0] != W.shape[1]:
                skipped += 1                                 # 非方阵：I+Δ 无定义，保持原样
                continue
            H = W.shape[0]
            prod = torch.eye(H, dtype=torch.float32)         # (I+Δ_k)…(I+Δ_1)
            for sd, sc in sds:
                A = sd[m + ".lora_A.weight"].float()
                B = sd[m + ".lora_B.weight"].float()
                delta = (B @ A) * (sc * a.scale)             # [H, H]
                prod = (torch.eye(H, dtype=torch.float32) + delta) @ prod
            sub.weight.data = (prod @ W).to(sub.weight.dtype)
            square += 1
    model = model.to(torch.bfloat16)

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    json.dump({"adapters": names, "mode": "chain", "scale": a.scale, "base": MODEL},
              open(os.path.join(a.out, "merge_recipe.json"), "w"), ensure_ascii=False, indent=1)
    print("saved %s  (方阵 %d 个走了乘法链，非方阵 %d 个保持原样，链长 %d)" % (
        a.out, square, skipped, len(names)))


if __name__ == "__main__":
    main()
