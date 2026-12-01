# -*- coding: utf-8 -*-
"""直接加权合并：以 a1b1 为单位。

    W += n1 · (alpha1/r1) · A1B1  +  n2 · (alpha2/r2) · A2B2

每个分支先乘成完整的 [H,H]，再按系数相加。没有因子相加，所以不存在交叉项。
合并完就是一张普通矩阵，和 base 权重没有区别。

用法:
  python merge_ab.py --adapters lora-vs1-r,lora-vs1-k --n 0.82,0.18 --out merged-s1
"""
import argparse, json, os, shutil, torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
# 本地有 models/qwen2.5-0.5b 就用它，没有就回落到 HF hub 上的公开权重（跟 eval_m.py 一致）
_LOCAL_BASE = os.path.join(HERE, "models", "qwen2.5-0.5b")
MODEL = os.environ.get("BASE_MODEL") or (_LOCAL_BASE if os.path.isdir(_LOCAL_BASE) else "Qwen/Qwen2.5-0.5B-Instruct")


def merge(adapters, ns, out_dir, save=True):
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                 trust_remote_code=True)
    total = {}
    for a, n in zip(adapters, ns):
        cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
        sc = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(os.path.join(HERE, a, "adapter_model.safetensors"))
        mods = sorted({k.split(".lora_A.weight")[0] for k in sd if ".lora_A.weight" in k})
        for m in mods:
            R = sd[m + ".lora_B.weight"].float() @ sd[m + ".lora_A.weight"].float()   # a1b1
            d = R * (sc * n)
            total[m] = total.get(m, 0) + d if m in total else d
        print("  %-16s n=%.3f scaling=%.1f mods=%d" % (a, n, sc, len(mods)), flush=True)

    with torch.no_grad():                      # 每个模块只往 bf16 上加一次
        for m, d in total.items():
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(d.to(sub.weight.dtype))
    model = model.to(torch.bfloat16)

    if save:
        os.makedirs(out_dir, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)
        json.dump({"adapters": adapters, "ns": list(ns), "base": MODEL},
                  open(os.path.join(out_dir, "merge_recipe.json"), "w"), ensure_ascii=False, indent=1)
        print("saved", out_dir)
    return model, tok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--n", required=True, help="逗号分隔，跟 adapters 一一对应")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    merge(a.adapters.split(","), [float(x) for x in a.n.split(",")], a.out or "merged-ab")
