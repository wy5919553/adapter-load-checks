# -*- coding: utf-8 -*-
"""verify_card —— 拿训练时记的账，对账现在这份适配器。

查三样（都是"范数查不到"的）：
  1. 文件指纹 sha256 —— 权重有没有被改过
  2. 缩放 s = α/r    —— 比例有没有被改过（这一档范数完全看不出来）
  3. rank / 目标模块 —— 结构有没有被换过

  python verify_card.py --adapter lora-know --card cards/lora-know.json
"""
import argparse
import hashlib
import json
import math
import os
import sys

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--card", required=True)
    a = ap.parse_args()

    cfg_p = os.path.join(a.adapter, "adapter_config.json")
    st_p = os.path.join(a.adapter, "adapter_model.safetensors")
    miss = [p for p in (a.card, cfg_p, st_p) if not os.path.exists(p)]
    if miss:
        print("找不到这些文件：")
        for p in miss:
            print("  - " + os.path.abspath(p))
        return 2

    card = json.load(open(a.card, encoding="utf-8"))
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    r = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    s = (alpha / math.sqrt(r)) if cfg.get("use_rslora") and r else (alpha / r if r else 1.0)
    sha = sha256(st_p)

    problems = []
    if sha != card["file_sha256"]:
        problems.append("文件指纹不一致（权重被改过）")
    if abs(s - card["s"]) > 1e-6:
        problems.append("缩放不一致：卡里 s=%.3f，现在 s=%.3f（α %s→%s，r %s→%s）"
                        % (card["s"], s, card["alpha"], alpha, card["r"], r))
    elif r != card["r"] or alpha != card["alpha"]:
        problems.append("α/r 写法变了但 s 相同")
    if cfg.get("target_modules") != card.get("target_modules"):
        problems.append("目标模块不一致")

    print("卡：%s" % a.card)
    print("  s     卡 %.3f / 现在 %.3f" % (card["s"], s))
    print("  sha   卡 %s… / 现在 %s…" % (card["file_sha256"][:12], sha[:12]))
    print("  r/α   卡 %s/%s / 现在 %s/%s" % (card["r"], card["alpha"], r, alpha))
    if problems:
        print("\nMISMATCH")
        for p in problems:
            print("  - " + p)
        return 1
    print("\nMATCH")
    return 0


if __name__ == "__main__":
    sys.exit(main())
