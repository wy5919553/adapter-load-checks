# -*- coding: utf-8 -*-
"""preflight —— 跑任何合并评测之前，先过这一道。

静态部分（秒级，不加载模型）：
  1. 每个适配器目录在不在、配置能不能读
  2. 有卡就对账：sha256、缩放 s、target_modules
  3. delta 范数低于阈值 → 标"空转"
  4. 按配置权重给出"谁是主力"——提醒必须在主力档上验证，否则失效看不见

动态部分（要加载模型，几十秒）它不代跑，只把命令打出来：装法检查在
`installed_check.py` 里，跑一次 PASS 才能往上报数。

  python preflight.py --base models/qwen2.5-0.5b --adapters lora-reason,lora-know --weights 0.18,0.82
  python preflight.py ... --cards cards
"""
import argparse
import hashlib
import json
import math
import os
import sys

from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def delta_norm(ad, s):
    """s·‖ΔW‖ over every pair: s·sqrt(Σ‖B·A‖²).  Reads the file only, no model."""
    sd = load_file(os.path.join(ad, "adapter_model.safetensors"))
    pairs = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            pairs.setdefault(k.split(".lora_A.")[0], [None, None])[0] = v
        elif ".lora_B." in k:
            pairs.setdefault(k.split(".lora_B.")[0], [None, None])[1] = v
    total = 0.0
    for _k, (A, B) in pairs.items():
        if A is None or B is None:
            continue
        ba = B.float() @ A.float()
        total += float((ba * ba).sum())
    return s * math.sqrt(total)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


ARCH_MODULES = {
    "qwen2": {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
              "embed_tokens", "lm_head"},
    "llama": {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
              "embed_tokens", "lm_head"},
}


def structure_notes(base_dir, adapter_dir, cfg, sd, r):
    """结构对不对得上：双重前缀、层号越界、形状不符、陌生模块。"""
    notes = []
    try:
        bcfg = json.load(open(os.path.join(base_dir, "config.json"), encoding="utf-8"))
    except Exception:
        return notes
    hidden = bcfg.get("hidden_size")
    inter = bcfg.get("intermediate_size")
    layers = bcfg.get("num_hidden_layers")
    mtype = (bcfg.get("model_type") or "").lower()

    dbl = sum(1 for k in sd if "base_model.model.base_model.model" in k)
    if dbl:
        notes.append("双重前缀(%d 个 key)" % dbl)

    idx = set()
    for k in sd:
        import re as _re
        m = _re.search(r"layers\.(\d+)\.", k)
        if m:
            idx.add(int(m.group(1)))
    if idx and layers and max(idx) >= layers:
        notes.append("层号越界(有第 %d 层，底座 %d 层)" % (max(idx), layers))

    bad = 0
    for k, v in sd.items():
        if ".lora_A." not in k or v.dim() < 2:
            continue
        if r and v.shape[0] != r:
            bad += 1
        elif hidden and inter and v.shape[1] not in (hidden, inter):
            bad += 1
    if bad:
        notes.append("形状不符(%d 个 A)" % bad)

    known = ARCH_MODULES.get(mtype)
    mods = set(cfg.get("target_modules") or [])
    if known and mods:
        strange = sorted(mods - known)
        if strange:
            notes.append("陌生模块(%s)" % "、".join(strange))
    return notes


def base_id(p):
    """适配器配置里声明的底座、和命令行给的底座，都取目录名/仓库名来回比。"""
    return os.path.basename(os.path.normpath(str(p or "").rstrip("/\\"))).strip().lower()


def scale_of(cfg):
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not r:
        return 1.0
    return (alpha / math.sqrt(r)) if cfg.get("use_rslora") else alpha / r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--cards", default="")
    a = ap.parse_args()

    ads = [x for x in a.adapters.split(",") if x]
    ws = [float(x) for x in a.weights.split(",")] if a.weights else [1.0] * len(ads)
    if len(ws) != len(ads):
        print("!! 权重个数 %d 与适配器个数 %d 不一致" % (len(ws), len(ads)))
        return 2

    bad = 0
    print("== 静态检查 ==")
    for ad, w in zip(ads, ws):
        cfg_p = os.path.join(ad, "adapter_config.json")
        st_p = os.path.join(ad, "adapter_model.safetensors")
        if not (os.path.exists(cfg_p) and os.path.exists(st_p)):
            print("  %-22s 缺文件 → 不能跑" % ad)
            bad += 1
            continue
        cfg = json.load(open(cfg_p, encoding="utf-8"))
        s = scale_of(cfg)
        notes = []

        # 底座匹配（审计论文的第一条）：声明的是哪个底座，跟现在要装的那个是不是一回事
        decl = cfg.get("base_model_name_or_path")
        if decl:
            a_id, d_id = base_id(a.base), base_id(decl)
            if a_id != d_id:
                if a_id in d_id or d_id in a_id:
                    notes.append("底座名相近但不等：声明 %s / 本地 %s" % (d_id, a_id))
                else:
                    notes.append("底座不符：声明 %s / 本地 %s" % (d_id, a_id))

        if a.cards:
            cp = os.path.join(a.cards, os.path.basename(os.path.normpath(ad)) + ".json")
            if os.path.exists(cp):
                card = json.load(open(cp, encoding="utf-8"))
                if sha256(st_p) != card["file_sha256"]:
                    notes.append("指纹不符")
                if abs(s - card["s"]) > 1e-6:
                    notes.append("缩放不符 卡%.2f/现%.2f" % (card["s"], s))
            else:
                notes.append("无卡")

        norm = None
        try:
            sd = load_file(st_p)
            norm = delta_norm(ad, s)
            if norm < 1.0:
                notes.append("空转(delta=%.2f)" % norm)
            notes.extend(structure_notes(a.base, ad, cfg, sd, cfg.get("r")))
        except Exception:
            notes.append("范数读不出")

        verdict = "OK" if not notes else "注意：" + "；".join(notes)
        print("  %-22s s=%.2f 权重=%.2f delta=%s  %s"
              % (ad, s, w, ("%.2f" % norm) if norm is not None else "?", verdict))
        if any(k in verdict for k in ("缺文件", "指纹不符", "缩放不符", "空转", "底座不符",
                                      "双重前缀", "层号越界", "形状不符", "陌生模块")):
            bad += 1

    top = max(ws)
    tied = [ads[i] for i, w in enumerate(ws) if abs(w - top) < 1e-9]
    if len(tied) == 1:
        print("\n主力模块（权重最大）：%s" % tied[0])
    else:
        print("\n主力模块（并列，权重都是 %g）：%s" % (top, "、".join(tied)))
        print("      并列的都在下面这一条检查里（a0/a1 各一行），看哪一路掉就行。")
    print("提醒：失效若发生在主力上，分数会明显掉；若主力没坏，坏的那个可能只值一两点——")
    print("      所以至少要在最高权重那一档验一次，否则等于没验。")

    print("\n== 动态检查（要跑，几十秒）==")
    print('python installed_check.py --base "%s" --adapters "%s" --weights "%s"'
          % (a.base, ",".join(ads), ",".join("%g" % x for x in ws)))

    print("\n%s" % ("GO（静态通过，先跑上面那条命令）" if bad == 0 else "NO-GO（%d 项有问题）" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
