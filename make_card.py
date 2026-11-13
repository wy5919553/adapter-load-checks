# -*- coding: utf-8 -*-
"""make_card —— 给适配器记一笔账：训练时是什么，就记成什么。

记的是"范数查不到的那部分"：缩放 s=α/r、rank、目标模块、文件指纹（sha256）、delta 范数。
之后加载时拿卡对账，就能抓到"装得上、也能跑，但比例被人改过"这一类。

  python make_card.py --adapter lora-know --cards cards
  python make_card.py --adapter lora-know --cards cards --print
"""
import argparse
import hashlib
import json
import math
import os
import sys

from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build(adapter_dir):
    cfg_p = os.path.join(adapter_dir, "adapter_config.json")
    st_p = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not (os.path.exists(cfg_p) and os.path.exists(st_p)):
        raise FileNotFoundError("缺 adapter_config.json 或 adapter_model.safetensors")
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    r = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    s = (alpha / math.sqrt(r)) if cfg.get("use_rslora") and r else (alpha / r if r else 1.0)
    sd = load_file(st_p)
    b_sq = sum(float(v.float().pow(2).sum()) for k, v in sd.items() if ".lora_B." in k)
    a_sq = sum(float(v.float().pow(2).sum()) for k, v in sd.items() if ".lora_A." in k)
    return {
        "adapter": os.path.basename(os.path.normpath(adapter_dir)),
        "r": r,
        "alpha": alpha,
        "s": s,
        "use_rslora": bool(cfg.get("use_rslora")),
        "target_modules": cfg.get("target_modules"),
        "base": cfg.get("base_model_name_or_path"),
        "file_sha256": sha256(st_p),
        "file_A": math.sqrt(a_sq),
        "file_B": math.sqrt(b_sq),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--cards", default="cards")
    ap.add_argument("--print", action="store_true", dest="show")
    a = ap.parse_args()

    try:
        c = build(a.adapter)
    except (FileNotFoundError, OSError) as e:
        print("读不了适配器 %s：%s" % (os.path.abspath(a.adapter), e))
        print("提示：目录里要有 adapter_config.json 和 adapter_model.safetensors。")
        return 2
    os.makedirs(a.cards, exist_ok=True)
    out = os.path.join(a.cards, c["adapter"] + ".json")
    json.dump(c, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("卡：%s  r=%s alpha=%s s=%.3f  A=%.4f B=%.4f  sha=%s"
          % (out, c["r"], c["alpha"], c["s"], c["file_A"], c["file_B"], c["file_sha256"][:12]))
    if a.show:
        print(json.dumps(c, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
