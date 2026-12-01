# -*- coding: utf-8 -*-
"""双支装置：把两个已训 LoRA 装成两支，各自算 B_i(A_i h)，从不合成 [H,H]。

    delta = 0.82·sc_r·B_r(A_r h) + 0.18·sc_k·B_k(A_k h)

这不是实验，是**同一份权重的另一种摆法**：s=0 时它等于矩阵级加权（真秩 2r），因此这一格
必然复现 `merge_ab.py --mode pure` 物化出来的 95.8 / 1.00。跑它的唯一用处是体检——确认
"两支分开算、不合成第三张"这条实现路径没走样，不是能测出新东西的地方。

三条定死的结论（2026-12-01 夜）：
  - 起作用的是底座；s 必须为 0，s≠0 的格子不是"架构的一个点"，是往回头路上走；
  - n（增益/剂量那两个可学标量）没有意义，它只是把交叉项按比例加回去，学出来的配比同理；
  - 因此这里的系数是写死的 0.82/0.18，训练入口和 (g,d) 一起删了。

用法（想复现物化那格就用 merge_ab.py；这个只在要核实现路径时跑）：
    python train_diff.py --limit 120

口径：reason_test_sys_v6 的前 120 条，贪心，256 token，跟 eval_merged.py 一致。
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
STEP = re.compile(r"第一步|步骤|首先|先算|拆成")


def load_branch(a):
    cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
    sd = load_file(os.path.join(HERE, a, "adapter_model.safetensors"))
    return sd, cfg["lora_alpha"] / cfg["r"]


class DiffLinear(torch.nn.Module):
    """y = W0 x + B_r(A_r x) + B_k(A_k x)。

    权重和 α/r 已经在装进来之前折进 A 里了（见 attach），所以这里没有任何系数——
    n1·a1 + n2·a2 的 n 不在前向路径上，也就不存在"调 n"这件事。
    """

    def __init__(self, base, Ar, Br, Ak, Bk):
        super().__init__()
        self.base = base
        self.register_buffer("Ar", Ar)
        self.register_buffer("Br", Br)
        self.register_buffer("Ak", Ak)
        self.register_buffer("Bk", Bk)

    def forward(self, x):
        xf = x.float()                       # 因子存 fp32，前向也在 fp32 里算，最后 cast 回去
        out = (xf @ self.Ar.T) @ self.Br.T + (xf @ self.Ak.T) @ self.Bk.T
        return self.base(x) + out.to(x.dtype)   # 走原模块，别漏 bias（Qwen2 的 qkv 有 bias）


def attach(model, sd_r, sc_r, sd_k, sc_k):
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    for m in mods:
        path = m.replace("base_model.model.", "")
        sub = model.get_submodule(path)
        # 系数折进 A：A ← (n·α/r)·A，于是前向只剩加法
        Ar = (W_R * sc_r * sd_r[m + ".lora_A.weight"].float()).requires_grad_(False)
        Br = sd_r[m + ".lora_B.weight"].float().requires_grad_(False)
        Ak = (W_K * sc_k * sd_k[m + ".lora_A.weight"].float()).requires_grad_(False)
        Bk = sd_k[m + ".lora_B.weight"].float().requires_grad_(False)
        new = DiffLinear(sub, Ar, Br, Ak, Bk)
        parent = model.get_submodule(path.rsplit(".", 1)[0])
        setattr(parent, path.rsplit(".", 1)[1], new)
    return len(mods)


def rows(path):
    out = []
    with open(os.path.join(HERE, path), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def evaluate(model, tok, device, data, tag, limit=120):
    import eval_m
    model.eval()
    ok, outs = 0, []
    with torch.no_grad():
        for r in data[:limit]:
            if r.get("q") is not None:
                msgs = [{"role": "user", "content": r["q"]}]
                gold = str(r["gold"])
            else:
                msgs = r["messages"]
                _g = msgs[-1]["content"]
                gold = eval_m.extract(_g)
                if gold is None:                     # 跟 eval_merged.py 一样：抽不到就取最后一行
                    _lines = [l for l in _g.strip().split("\n") if l.strip()]
                    gold = _lines[-1] if _lines else ""
                msgs = msgs[:-1]
            out = eval_m.gen(model, tok, msgs, device, 256)
            outs.append(out)
            pred, good = eval_m.grade(out, gold)
            ok += good
    n = len(outs)
    st = sum(1 for o in outs if STEP.search(o)) / n
    print("RESULT %-14s acc=%.1f  steps=%.2f" % (tag, ok / n * 100, st), flush=True)
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--adapters", default="lora-vs1-r,lora-vs1-k")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True, attn_implementation="sdpa")
    names = a.adapters.split(",")
    sdr, scr = load_branch(names[0])
    sdk, sck = load_branch(names[1])
    n = attach(model, sdr, scr, sdk, sck)
    model = model.to(device)
    print("挂上 %d 个双支模块，系数固定 0.82/0.18，无 n" % n, flush=True)

    test = rows("reason_test_sys_v6.jsonl")
    evaluate(model, tok, device, test, "双支(0.82,0.18)", a.limit)


if __name__ == "__main__":
    main()
