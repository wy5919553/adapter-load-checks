# -*- coding: utf-8 -*-
"""[可选] 装法检查：适配器到底进没进模型。需要 peft / transformers / torch。

不做顶层 import —— 主命令不该因为没装 torch 就跑不起来。
"""
from __future__ import annotations

import glob
import os


def _disk_bnorm(adapter_dir):
    from safetensors.torch import load_file

    cands = glob.glob(os.path.join(adapter_dir, "**", "adapter_model.safetensors"), recursive=True)
    if cands:
        sd = load_file(cands[0])
    else:
        import torch

        bins = glob.glob(os.path.join(adapter_dir, "**", "adapter_model.bin"), recursive=True)
        if not bins:
            raise FileNotFoundError("在 %s 里找不到 adapter_model.*" % adapter_dir)
        sd = torch.load(bins[0], map_location="cpu")
    return sum(float(v.detach().float().pow(2).sum()) for k, v in sd.items() if "lora_B" in k) ** 0.5


def _model_bnorm(model, adapter="default"):
    return sum(float(p.detach().float().pow(2).sum())
               for n, p in model.named_parameters() if "lora_B" in n and adapter in n) ** 0.5


def installed_check(base, adapter, load_4bit=False):
    try:
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
    except ImportError as e:
        print("跳过装法检查：缺少依赖（%s）。装法检查需要 torch / transformers / peft。" % e)
        return 0

    kwargs = {}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        # 量化模型上 accelerate 的 dispatch 会调 .to() 并报错；只读范数用不到它
        import transformers.modeling_utils as _mu
        _mu.dispatch_model = lambda model, **kw: model

    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    model = PeftModel.from_pretrained(model, adapter)

    d = _disk_bnorm(adapter)
    m = _model_bnorm(model)
    print("[4] 装法检查                ", end="")
    if d == 0:
        print("[?]")
        print("    磁盘上 B 全零，适配器本身是空壳，无法判断")
        return 1
    if m == 0:
        print("[xx]")
        print("    模型内 B 范数 0.0000，磁盘 %.4f —— 没装上（静默失败）" % d)
        return 1
    if abs(m - d) <= max(1e-3, 0.01 * d):
        print("[ok]")
        print("    模型内 %.4f ≈ 磁盘 %.4f，装上了" % (m, d))
        return 0
    print("[!!]")
    print("    模型内 %.4f 与磁盘 %.4f 不符，查缩放或重复加载" % (m, d))
    return 1
