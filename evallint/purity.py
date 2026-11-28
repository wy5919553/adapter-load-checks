# -*- coding: utf-8 -*-
"""纯净性检查：环境纯净（模型里还挂着不该在的适配器）+ 权重纯净（合并后混没混别的路）。

两个检查都只在装了 peft 的环境里可用；传进来的是已经加载好的模型。
"""
from __future__ import annotations

import os
import json
import glob


def adapter_names(model):
    """从模型里实际挂着的 LoRA 路反推 adapter 名。"""
    names = set()
    for name, _ in model.named_modules():
        if ".lora_A." in name or ".lora_embedding_A." in name:
            parts = name.replace(".lora_embedding_A.", ".lora_A.").split(".")
            i = parts.index("lora_A")
            if i + 1 < len(parts):
                names.add(parts[i + 1])
    return names


def env_purity(model, expected):
    """环境纯净：模型里恰好在预期的适配器集合上，多一个都算不纯净。"""
    got = adapter_names(model)
    exp = set(expected)
    extra = sorted(got - exp)
    missing = sorted(exp - got)
    ok = not extra and not missing
    return {
        "ok": ok,
        "expected": sorted(exp),
        "found": sorted(got),
        "extra": extra,
        "missing": missing,
        "note": ("模型里恰好只挂着预期的适配器" if ok
                 else "多出 %s；缺 %s" % (extra or "无", missing or "无")),
    }


def _read_adapter(d):
    import torch
    from safetensors.torch import load_file as safe_load
    cands = glob.glob(os.path.join(d, "**", "adapter_model.safetensors"), recursive=True)
    if cands:
        return safe_load(cands[0])
    bins = glob.glob(os.path.join(d, "**", "adapter_model.bin"), recursive=True)
    if not bins:
        raise FileNotFoundError("%s 里没有 adapter_model.*" % d)
    return torch.load(bins[0], map_location="cpu")


def _pair_keys(asd, base):
    """在适配器 state_dict 里找到某个模块的 A/B 键。

    模型 state_dict 与适配器文件的键有时差一层 base_model.model. 前缀，两种都试。
    """
    ka, kb = base + ".lora_A.weight", base + ".lora_B.weight"
    if ka in asd and kb in asd:
        return ka, kb

    def strip(k):
        return k[len("base_model.model."):] if k.startswith("base_model.model.") else k

    lut = {strip(k): k for k in asd}
    if strip(ka) in lut and strip(kb) in lut:
        return lut[strip(ka)], lut[strip(kb)]
    for n in (3, 4):
        parts = base.split(".")
        if len(parts) >= n:
            tail = ".".join(parts[-n:])
            for k in asd:
                if k.endswith(tail + ".lora_A.weight"):
                    kb2 = k[: -len(".lora_A.weight")] + ".lora_B.weight"
                    if kb2 in asd:
                        return k, kb2
    return None


def weight_purity(model, adapters, weights, merged_name="merged", combination_type="linear"):
    """权重纯净：合并后的 A'/B' 是否恰好等于 Σ√(w·α/r)·A 与 Σ√(w·α/r)·B。

    不等于 → 混进了别的东西（旧版本、别的路、或合并算子不是因子级 √ 加权）。
    只对 combination_type="linear" 有逐位判据；其他组合方式不适用，报跳过，不判错。
    """
    import torch

    if combination_type != "linear":
        return {"ok": True, "skipped": True,
                "note": "组合方式 %s 没有逐位判据，跳过权重比对（本检查只覆盖 linear）" % combination_type}

    suffix = ".lora_A.%s.weight" % merged_name
    sd = model.state_dict()
    keys = [k for k in sd if k.endswith(suffix)]
    if not keys:
        return {"ok": False, "note": "没有找到合并后的 lora_A.%s.weight，无法检查" % merged_name}

    cache = {}
    for adir in adapters:
        asd = _read_adapter(adir)
        with open(os.path.join(adir, "adapter_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cache[adir] = (asd, cfg.get("lora_alpha", 8) / cfg.get("r", 8))

    worstA = worstB = 0.0
    cross = None
    checked = 0
    missing = []
    for key in keys:
        base = key[: -len(suffix)]
        kbm = base + ".lora_B.%s.weight" % merged_name
        if kbm not in sd:
            missing.append(base)
            continue
        Am, Bm = sd[key].float(), sd[kbm].float()
        predA = torch.zeros_like(Am)
        predB = torch.zeros_like(Bm)
        intent = None
        matched = True
        for adir, w in zip(adapters, weights):
            asd, s = cache[adir]
            pair = _pair_keys(asd, base)
            if pair is None:
                matched = False
                break
            ka, kb = pair
            c = (abs(w) * s) ** 0.5
            predA += c * asd[ka].float()
            predB += c * asd[kb].float()
            term = w * s * (asd[kb].float() @ asd[ka].float())
            intent = term if intent is None else intent + term
        if not matched or intent is None:
            missing.append(base)
            continue
        worstA = max(worstA, float((Am - predA).abs().max() / predA.abs().max()))
        worstB = max(worstB, float((Bm - predB).abs().max() / predB.abs().max()))
        ratio = float((Bm @ Am - intent).norm() / intent.norm())
        cross = ratio if cross is None else max(cross, ratio)
        checked += 1

    if checked == 0:
        return {"ok": False, "note": "合并后的模块一个都没匹配上适配器，无法检查"}

    ok = worstA < 1e-3 and worstB < 1e-3
    note = (("合并结果与因子级 √ 加权逐位吻合（%d 个模块）；B′A′ 比矩阵级加权大 %.3f 倍（交叉项，属设计）"
             % (checked, cross)) if ok else
            ("合并结果与因子级 √ 加权不符（%d 个模块）：A′ 最大相对差 %.2e / B′ %.2e"
             % (checked, worstA, worstB)))
    if missing:
        note += "；%d 个模块没匹配上" % len(missing)
    return {"ok": ok, "modules": checked, "module": "全部" if checked > 1 else "1 个",
            "rel_A": worstA, "rel_B": worstB, "cross_ratio": cross,
            "missing": missing[:5], "note": note}
