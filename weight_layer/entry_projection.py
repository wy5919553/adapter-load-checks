# -*- coding: utf-8 -*-
"""量“扰动落在入口方向上多少”：一次前向 + 一次反向，不生成。

入口函数取第一个生成 token 上「第一步」与「答案」的 logit 差：

    L = mean_items( logit(第一步) − logit(答案) )

对每个模块的权重求 dL/dW，得到一个方向 G；再对每种扰动算

    cos_m = <Δ_m, G_m> / (‖Δ_m‖·‖G_m‖)

最后报全模块的中位数。预测：cos 越大，行为越容易往“直接答”翻。

    python entry_projection.py --limit 40
"""
import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_LOCAL_BASE = os.path.join(HERE, "models", "qwen2.5-0.5b")
MODEL = os.environ.get("BASE_MODEL") or (_LOCAL_BASE if os.path.isdir(_LOCAL_BASE) else "Qwen/Qwen2.5-0.5B-Instruct")
W_R, W_K = 0.82, 0.18
BUCKETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def load_adapter(a):
    cfg = json.load(open(os.path.join(a, "adapter_config.json"), encoding="utf-8"))
    return load_file(os.path.join(a, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


def deltas(sd_r, sc_r, sd_k, sc_k, kind, seed=0):
    """返回 {模块名: Δ}，kind = cross / random / magnitude / trunc10。"""
    q = math.sqrt(W_R * sc_r * W_K * sc_k)
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    out = {}
    g = torch.Generator().manual_seed(seed)
    for m in mods:
        Ar = sd_r[m + ".lora_A.weight"].float()
        Br = sd_r[m + ".lora_B.weight"].float()
        Ak = sd_k[m + ".lora_A.weight"].float()
        Bk = sd_k[m + ".lora_B.weight"].float()
        clean = W_R * sc_r * (Br @ Ar) + W_K * sc_k * (Bk @ Ak)
        cross = q * (Br @ Ak + Bk @ Ar)
        if kind == "cross":
            d = cross
        elif kind == "random":
            ra = (torch.rand(Ar.shape[0], Ar.shape[1], generator=g) * 2 - 1) / math.sqrt(Ar.shape[1])
            cand = Br @ ra
            d = cand * (cross.norm() / max(cand.norm(), 1e-12))
        elif kind == "magnitude":
            d = 0.2 * clean                     # 等价于整体 ×1.2 时多出来的那部分
        elif kind == "trunc":
            U, S, Vh = torch.linalg.svd(clean, full_matrices=False)
            low = (U[:, 2:] * S[2:]) @ Vh[2:]   # 砍掉最大的两个方向之前，先看“去掉弱方向”那部分?
            d = clean - (U[:, :2] * S[:2]) @ Vh[:2]   # 只留弱方向（被截断丢掉的那部分）
        else:
            raise SystemExit("unknown kind")
        out[m] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="lora-vs1-r,lora-vs1-k")
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True, attn_implementation="sdpa").to(device)
    names = a.adapters.split(",")
    sd_r, sc_r = load_adapter(names[0])
    sd_k, sc_k = load_adapter(names[1])

    # 先挂上干净增量（参照点），再求入口函数对它各模块的梯度
    q = math.sqrt(W_R * sc_r * W_K * sc_k)
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    with torch.no_grad():
        for m in mods:
            Ar = sd_r[m + ".lora_A.weight"].float()
            Br = sd_r[m + ".lora_B.weight"].float()
            Ak = sd_k[m + ".lora_A.weight"].float()
            Bk = sd_k[m + ".lora_B.weight"].float()
            d = W_R * sc_r * (Br @ Ar) + W_K * sc_k * (Bk @ Ak)
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(d.to(device=device, dtype=sub.weight.dtype))

    step_ids = tok.encode("第一步", add_special_tokens=False)
    ans_ids = tok.encode("答案", add_special_tokens=False)
    print("token ids: 第一步=%s 答案=%s" % (step_ids[:3], ans_ids[:3]))

    data = [json.loads(l) for l in open(os.path.join(HERE, "reason_test_sys_v6.jsonl"), encoding="utf-8") if l.strip()][: a.limit]
    params = {}
    for m in mods:
        path = m.replace("base_model.model.", "")
        sub = model.get_submodule(path)
        sub.weight.requires_grad_(True)
        params[m] = sub.weight

    total = 0.0
    for r in data:
        msgs = r["messages"][:-1]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(device)
        out = model(**ids)
        logits = out.logits[0, -1].float()
        total = total + (logits[step_ids[0]] - logits[ans_ids[0]])
    loss = total / len(data)
    loss.backward()
    print("入口函数 L = %.3f（正=更想说“第一步”，负=更想说“答案”）" % loss.item())

    grads = {m: p.grad.detach().float().clone() if p.grad is not None else None for m, p in params.items()}

    # 一阶预测：ΔL ≈ Σ_m <Δ_m, G_m>；再实测同一扰动下的 L 做对照
    print("\n%-10s %14s %14s %12s" % ("扰动", "预测 ΔL", "实测 ΔL", "步骤率"))
    base_L = loss.item()
    for kind in ("cross", "random", "magnitude", "trunc"):
        ds = deltas(sd_r, sc_r, sd_k, sc_k, kind)
        pred = 0.0
        for m, d in ds.items():
            g_ = grads.get(m)
            if g_ is None or g_.shape != d.shape:
                continue
            pred += float((d * g_.cpu()).sum())
        # 实测：把扰动加进去（-d 撤销之前的干净增量再加扰动版本）
        L = measure(model, tok, data, device, ds)
        print("%-10s %14.4f %14.4f" % (kind, pred, L - base_L))
    return 0


def measure(model, tok, data, device, ds):
    """在当前权重（已含干净增量）上再叠 ds，测入口函数；测完撤销。"""
    step_ids = tok.encode("第一步", add_special_tokens=False)
    ans_ids = tok.encode("答案", add_special_tokens=False)
    with torch.no_grad():
        for m, d in ds.items():
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(d.to(device=device, dtype=sub.weight.dtype))
        total = 0.0
        for r in data:
            prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").to(device)
            logits = model(**ids).logits[0, -1].float()
            total = total + (logits[step_ids[0]] - logits[ans_ids[0]])
        L = (total / len(data)).item()
        for m, d in ds.items():
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(-d.to(device=device, dtype=sub.weight.dtype))
    return L

if __name__ == "__main__":
    sys.exit(main())
