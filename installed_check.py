# -*- coding: utf-8 -*-
"""installed_check —— 五分钟能跑完的一件事：这次跑，适配器真的装进模型了吗？

为什么需要：装法坏了，分数会自己装成"正常"。实测过一格：坏装法 87.5%、好装法 89.2%，
差 1.7 点，看分数永远发现不了；而文件里的范数是 1.7821、模型里是 0.0000。

用法：
  python installed_check.py --base models/qwen2.5-0.5b --adapters lora-reason,lora-know --weights 0.36,0.64
  python installed_check.py ... --sloppy        # 故意用坏的装法，看它报 FAIL

判定：文件里 lora_B 非零、模型里为零 → FAIL（这个适配器没装上）。
输出：一行结论 + 固定格式的 json（verdict / 每个适配器的 file_B / loaded_B）。
"""
import argparse
import json
import math
import os
import sys

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM



_ORIG_FP = AutoModelForCausalLM.from_pretrained


def _fp_4bit(*args, **kw):
    if os.environ.get("EVAL_LOAD_4BIT") == "1":
        from transformers import BitsAndBytesConfig
        kw.pop("torch_dtype", None)
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    return _ORIG_FP(*args, **kw)


AutoModelForCausalLM.from_pretrained = _fp_4bit


def file_norm(adapter_dir):
    p = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(p):
        return None
    sd = load_file(p)
    return math.sqrt(sum(float(v.float().pow(2).sum()) for k, v in sd.items() if ".lora_B." in k))


def file_module_norms(adapter_dir):
    """逐模块的 ‖B‖（总和之外的一层：能看出是不是只装上一半）。"""
    p = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(p):
        return []
    sd = load_file(p)
    out = []
    for k, v in sd.items():
        if ".lora_B." in k:
            out.append(math.sqrt(float(v.float().pow(2).sum())))
    return sorted(out)


def loaded_norms(model):
    sq = {}
    for _, mod in model.named_modules():
        lb = getattr(mod, "lora_B", None)
        if lb is None or not hasattr(lb, "items"):
            continue
        for name, layer in lb.items():
            w = getattr(layer, "weight", None)
            if w is not None:
                sq[name] = sq.get(name, 0.0) + float(w.detach().float().pow(2).sum())
    return {k: math.sqrt(v) for k, v in sq.items()}


def loaded_module_norms(model):
    """逐模块的 ‖B‖，按适配器名分组，已排序。"""
    out = {}
    for _, mod in model.named_modules():
        lb = getattr(mod, "lora_B", None)
        if lb is None or not hasattr(lb, "items"):
            continue
        for name, layer in lb.items():
            w = getattr(layer, "weight", None)
            if w is not None:
                out.setdefault(name, []).append(math.sqrt(float(w.detach().float().pow(2).sum())))
    return {k: sorted(v) for k, v in out.items()}


def module_diff(a, b, tol=1e-3):
    """两份逐模块范数里，对不上的个数（按排序后一一比，名字前缀差异不影响）。"""
    if len(a) != len(b):
        return max(len(a), len(b)), len(a), len(b)
    bad = sum(1 for x, y in zip(a, b) if abs(x - y) > tol)
    return bad, len(a), len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True, help="逗号分隔的适配器目录")
    ap.add_argument("--weights", default="")
    ap.add_argument("--sloppy", action="store_true", help="用嵌套 from_pretrained 的坏装法")
    ap.add_argument("--json", default="")
    ap.add_argument("--load_4bit", action="store_true", help="load base in 4bit (bitsandbytes); for 7B on 8GB")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    ads = [x for x in a.adapters.split(",") if x]
    ws = [float(x) for x in a.weights.split(",")] if a.weights else [1.0] * len(ads)

    # 先验输入再加载：路径写错时，别让 transformers 把它当 HF 仓库名去网上找（那样会静默等很久）
    if a.load_4bit:
        os.environ["EVAL_LOAD_4BIT"] = "1"
    base = os.path.abspath(os.path.expanduser(a.base))
    ad_dirs = [os.path.abspath(os.path.expanduser(x)) for x in ads]
    problems = []
    if not os.path.isdir(base):
        problems.append("--base 不是目录：%s（解析为 %s）" % (a.base, base))
    elif not os.path.exists(os.path.join(base, "config.json")):
        problems.append("--base 目录里没有 config.json：%s" % base)
    for ad, adx in zip(ads, ad_dirs):
        if not os.path.isdir(adx):
            problems.append("适配器目录不存在：%s（解析为 %s）" % (ad, adx))
            continue
        miss = [f for f in ("adapter_config.json", "adapter_model.safetensors")
                if not os.path.exists(os.path.join(adx, f))]
        if miss:
            problems.append("适配器 %s 缺文件：%s" % (adx, "、".join(miss)))
    if a.weights and len(ws) != len(ads):
        problems.append("--weights 给了 %d 个，--adapters 有 %d 个" % (len(ws), len(ads)))
    if problems:
        print("输入有问题，没有加载模型：")
        for p in problems:
            print("  - " + p)
        print("\n当前目录：%s" % os.getcwd())
        print("提示：本脚本不联网下载。--base 要指向含 config.json 的本地目录，")
        print("      --adapters 每一项要有 adapter_config.json 和 adapter_model.safetensors。")
        return 2

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True)
    for i, adx in enumerate(ad_dirs):
        name = "a%d" % i
        if i == 0:
            model = PeftModel.from_pretrained(model, adx, adapter_name=name)
        elif a.sloppy:
            # 坏路径：第二个适配器也走嵌套 from_pretrained，会被静默丢掉
            model = PeftModel.from_pretrained(model, adx, adapter_name=name)
        else:
            # 正确路径：加载进已有 PeftModel
            model.load_adapter(adx, adapter_name=name)
    # 先量每个适配器自己的范数，再做合并——合并之后单独适配器的模块可能被替掉
    model = model.to(a.device).eval()
    got = loaded_norms(model)
    got_mod = loaded_module_norms(model)
    if len(ads) > 1:
        try:
            model.add_weighted_adapter(["a%d" % i for i in range(len(ads))], ws, "merged",
                                       combination_type="linear")
            model.set_adapter("merged")
        except Exception as e:
            print("（合并这一步失败，不影响上面的装法判定：%s）" % str(e)[:80])
    report = {"verdict": "PASS", "adapters": {}, "sloppy": a.sloppy}
    for i, adx in enumerate(ad_dirs):
        f = file_norm(adx)
        name = "a%d" % i
        l = got.get(name)
        report["adapters"][name] = {"dir": adx, "file_B": f, "loaded_B": l}
        if f is not None and f < 1e-9:
            # 文件本身就是全零：这个适配器是空转，装没装都等于没有
            report["verdict"] = "NOOP"
        elif f and f > 1e-9 and (l is None or l < 1e-9):
            report["verdict"] = "FAIL"
        note = ("← 没装进去" if (f and f > 1e-9 and (l is None or l < 1e-9))
                else ("← 文件里就是全零" if (f is not None and f < 1e-9) else ""))

        # 逐模块再对一遍：总量对得上、但只装上一半的情况，只有这一层看得出来
        fm = file_module_norms(adx)
        lm = got_mod.get(name) or []
        bad, nf, nl = module_diff(fm, lm)
        report["adapters"][name]["modules"] = {"file": nf, "loaded": nl, "mismatch": bad}
        if fm:
            if bad:
                note = (note + " " if note else "") + "逐层 %d/%d 对不上" % (bad, nf)
            else:
                note = (note + " " if note else "") + "逐层 %d 层一致" % nf

        print("%-6s 文件 %-8s 模型里 %-8s %s" % (
            name, "%.4f" % f if f is not None else "缺失",
            "%.4f" % l if l is not None else "缺失", note))

    print("\n%s" % report["verdict"])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
        print("报告：%s" % a.json)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
