# -*- coding: utf-8 -*-
"""按桶给交叉项：一次只在一个模块桶上放 s·cross，其余只放干净项。

目的：找入口在哪一桶。六桶 = q / k / v / o / gate+up / down。
    python eval_bucket.py --bucket v --s 1.0 --limit 60
    python eval_bucket.py --all --limit 60        # 六桶串行跑一遍

参照：干净全开 = 96.7/1.00；交叉全开 = 77.0/0.31。
"""
import argparse
import json
import math
import os
import re
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_LOCAL_BASE = os.path.join(HERE, "models", "qwen2.5-0.5b")
MODEL = os.environ.get("BASE_MODEL") or (_LOCAL_BASE if os.path.isdir(_LOCAL_BASE) else "Qwen/Qwen2.5-0.5B-Instruct")
W_R, W_K = 0.82, 0.18
BUCKETS = ["q", "k", "v", "o", "gate_up", "down"]
STEP = re.compile(r"第一步|步骤|首先|先算|拆成")


def bucket_of(m):
    base = m.rsplit(".", 1)[-1]
    if base in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return base[0]
    if base in ("gate_proj", "up_proj"):
        return "gate_up"
    if base == "down_proj":
        return "down"
    return "other"


def load_adapter(a):
    cfg = json.load(open(os.path.join(a, "adapter_config.json"), encoding="utf-8"))
    return load_file(os.path.join(a, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


def build(sd_r, sc_r, sd_k, sc_k, s, buckets):
    """干净项全开；cross 只加在 buckets 里的模块上。"""
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                 trust_remote_code=True)
    q = math.sqrt(W_R * sc_r * W_K * sc_k)
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    hit = 0
    with torch.no_grad():
        for m in mods:
            Ar = sd_r[m + ".lora_A.weight"].float()
            Br = sd_r[m + ".lora_B.weight"].float()
            Ak = sd_k[m + ".lora_A.weight"].float()
            Bk = sd_k[m + ".lora_B.weight"].float()
            d = W_R * sc_r * (Br @ Ar) + W_K * sc_k * (Bk @ Ak)
            if bucket_of(m) in buckets:
                d = d + s * q * (Br @ Ak + Bk @ Ar)
                hit += 1
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(d.to(sub.weight.dtype))
    return model.to(torch.bfloat16), tok, hit


def evaluate(model, tok, device, data, tag, limit):
    import eval_m
    model.eval()
    ok, outs = 0, []
    with torch.no_grad():
        for r in data[:limit]:
            msgs = r["messages"]
            _g = msgs[-1]["content"]
            gold = eval_m.extract(_g)
            if gold is None:
                _lines = [l for l in _g.strip().split("\n") if l.strip()]
                gold = _lines[-1] if _lines else ""
            out = eval_m.gen(model, tok, msgs[:-1], device, 256)
            outs.append(out)
            ok += eval_m.grade(out, gold)[1]
    n = len(outs)
    steps = sum(1 for o in outs if STEP.search(o))
    print("RESULT %-18s acc=%.1f steps=%.2f n=%d" % (tag, ok / n * 100, steps / n, n), flush=True)
    return ok / n, steps / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="")
    ap.add_argument("--buckets", default="", help="逗号分隔，多桶一起给交叉项")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=60)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sd_r, sc_r = load_adapter("lora-vs1-r")
    sd_k, sc_k = load_adapter("lora-vs1-k")
    data = [json.loads(l) for l in open(os.path.join(HERE, "reason_test_sys_v6.jsonl"), encoding="utf-8") if l.strip()]

    todo = BUCKETS if a.all else ([a.bucket] if a.bucket else [])
    if a.buckets:
        todo = [a.buckets]
    for b in todo:
        sel = set(b.split(",")) if a.buckets else {b}
        model, tok, hit = build(sd_r, sc_r, sd_k, sc_k, a.s, sel)
        model = model.to(device)
        evaluate(model, tok, device, data, "s=%.2f@%s(%d)" % (a.s, b, hit), a.limit)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
