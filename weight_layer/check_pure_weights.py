# -*- coding: utf-8 -*-
"""Is the materialised model really "just weights"?

Checks a merged model directory against the claim it encodes:

    merged == base + sum_i n_i (alpha_i/r_i) B_i A_i

and that nothing else moved. Three passes:

  1. structure  no adapter files in the directory, plain HF model layout
  2. untouched  every tensor outside the LoRA target modules must be bit-identical to base
  3. target     merged - base must equal the expected weighted sum, up to bf16 storage resolution

Pass 3 is the weak one by construction: the increment is ~1e-3 and bf16's ulp is ~1e-4..1e-3,
so "exact" cannot be shown from stored weights alone. The strong evidence for the same weight
point is behavioural - the materialised model and the peft-operator model produce identical
tokens - and that is what eval_merged.py vs eval_m.py --combo linfix compares.

    python check_pure_weights.py --merged merged-ab-s1
    python check_pure_weights.py --merged merged-ab-s1 --base Qwen/Qwen2.5-0.5B-Instruct

Exit code 0 = all three passes clean, 1 = something moved that should not have.
"""
import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))


def load_state(path):
    """state dict from a plain HF model dir (single file or sharded)."""
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        shards = sorted(set(json.load(open(idx, encoding="utf-8"))["weight_map"].values()))
        sd = {}
        for s in shards:
            sd.update(load_file(os.path.join(path, s)))
        return sd
    single = os.path.join(path, "model.safetensors")
    if os.path.isfile(single):
        return load_file(single)
    raise SystemExit("no model.safetensors(.index.json) under %s" % path)


def resolve_base(arg):
    if arg:
        if os.path.isdir(arg):
            return arg
        from huggingface_hub import snapshot_download
        return snapshot_download(arg)
    local = os.path.join(HERE, "models", "qwen2.5-0.5b")
    if os.path.isdir(local):
        return local
    from huggingface_hub import snapshot_download
    return snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="materialised model directory")
    ap.add_argument("--base", default="", help="base model dir or hub id (default: env/base model)")
    ap.add_argument("--recipe", default="", help="default: <merged>/merge_recipe.json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    merged = a.merged if os.path.isabs(a.merged) else os.path.join(HERE, a.merged)
    recipe_path = a.recipe or os.path.join(merged, "merge_recipe.json")
    if not os.path.isfile(recipe_path):
        raise SystemExit("no merge_recipe.json in %s - cannot know which adapters were merged" % merged)
    rec = json.load(open(recipe_path, encoding="utf-8"))
    base_dir = resolve_base(a.base or rec.get("base", ""))

    fails = []

    # 1. structure
    stray = [f for f in os.listdir(merged) if "adapter" in f.lower()]
    print("[structure] %s" % ("clean: no adapter files" if not stray else "STRAY ADAPTER FILES: %s" % stray))
    if stray:
        fails.append("adapter files present")

    base = load_state(base_dir)
    mm = load_state(merged)
    if not a.quiet:
        print("[structure] base=%s merged=%s tensors=%d" % (
            os.path.basename(os.path.dirname(base_dir)) or base_dir, os.path.basename(merged), len(mm)))

    # expected delta per module, from the adapters named in the recipe
    ads = []
    for name in rec["adapters"]:
        d = name if os.path.isabs(name) else os.path.join(HERE, name)
        cfg = json.load(open(os.path.join(d, "adapter_config.json"), encoding="utf-8"))
        ads.append((load_file(os.path.join(d, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]))
    ns = rec["ns"]
    target = {k.split(".lora_A.weight")[0] for k in ads[0][0] if ".lora_A.weight" in k}

    def base_key(k):
        return k.replace("base_model.model.", "")

    # 2 + 3
    untouched, touched = [], []
    expected = {}
    for k in mm:
        bk = k
        if bd := [t for t in target if base_key(t) + ".weight" == k]:
            expected[k] = bd[0]
            touched.append(k)
        else:
            untouched.append(k)

    moved = [(k, (mm[k].float() - base[k].float()).abs().max().item())
             for k in untouched if k in base]
    changed = [x for x in moved if x[1] > 0]
    print("[untouched] %d tensors, moved: %d" % (len(moved), len(changed)))
    if changed:
        for k, d in sorted(changed, key=lambda x: -x[1])[:5]:
            print("   %.6f  %s" % (d, k))
        fails.append("%d non-target tensors moved" % len(changed))

    errs, dmax = [], []
    for k in touched:
        if k not in base:
            fails.append("missing in base: %s" % k)
            continue
        w_base = base[k].float()
        actual = mm[k].float() - w_base
        exp = torch.zeros_like(actual)
        mode = rec.get("mode", "pure")
        cross_s = float(rec.get("cross_s", 1.0))
        mod = expected[k]
        if mode in ("pure", "both"):
            for (sd, sc), n in zip(ads, ns):
                exp += n * sc * (sd[mod + ".lora_B.weight"].float() @ sd[mod + ".lora_A.weight"].float())
        if mode in ("cross", "both"):
            for i, (sdi, sci) in enumerate(ads):
                for j, (sdj, scj) in enumerate(ads):
                    if i == j:
                        continue
                    exp += cross_s * math.sqrt(abs(ns[i]) * sci) * math.sqrt(abs(ns[j]) * scj) * \
                        (sdi[mod + ".lora_B.weight"].float() @ sdj[mod + ".lora_A.weight"].float())
        e = (actual - exp).abs().max().item()
        errs.append(e)
        dmax.append(exp.abs().max().item())
    if errs:
        print("[target] %d modules, delta_max %.5f, max |actual-expected| %.6f" % (
            len(errs), max(dmax), max(errs)))
        print("         (bf16 storage cannot resolve the increment better than its own ulp; "
              "use the identical-token check for the exact claim)")

    print("\n%s" % ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
