# -*- coding: utf-8 -*-
"""复现脚本（骨架）：三种装法各跑一遍 40 道题，输出逐条明细。

只差一件事要你自己写：judge()——按说明里的两条规则判对错。
其余都能直接跑，不用改。

  python replicate.py --mode bad    # ① 两个都用 from_pretrained
  python replicate.py --mode fix    # ② 第二个用 load_adapter
  python replicate.py --mode mat    # ③ 自己把权重加进去

结果写到 result-<mode>.csv 和 result-<mode>.json
"""
import argparse, csv, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "qwen2.5-0.5b")
A = os.path.join(HERE, "lora-reason")
B = os.path.join(HERE, "lora-know")
DATA = os.path.join(HERE, "replication-40.jsonl")
W = (0.18, 0.82)
MAX_NEW = 128


def load(mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()

    # ③ 不走 peft：自己读 safetensors，把 w*(alpha/r)*B@A 加到权重上
    if mode == "mat":
        from safetensors.torch import load_file
        for path, w in zip((A, B), W):
            cfg = json.load(open(os.path.join(path, "adapter_config.json"), encoding="utf-8"))
            sd = load_file(os.path.join(path, "adapter_model.safetensors"))
            scale = cfg["lora_alpha"] / cfg["r"]
            pairs = {}
            for k, v in sd.items():
                m = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
                if m:
                    pairs.setdefault(m.group(1), {})[m.group(2)] = v.float()
            for mod, p in pairs.items():
                if "A" in p and "B" in p:
                    delta = (p["B"] @ p["A"]) * scale * w
                    tgt = base.get_submodule(mod)
                    tgt.weight.data += delta.to(tgt.weight.dtype)
        return base, tok

    if mode == "bad":
        m = PeftModel.from_pretrained(base, A, adapter_name="a0")
        m = PeftModel.from_pretrained(m, B, adapter_name="a1")   # ① 注意传的是 m
    else:
        m = PeftModel.from_pretrained(base, A, adapter_name="a0")
        m.load_adapter(B, adapter_name="a1")                     # ② 差别只在这一行
    m.add_weighted_adapter(["a0", "a1"], list(W), "merged", combination_type="linear")
    m.set_adapter("merged")
    return m, tok


def gen(model, tok, msgs):
    import torch
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def judge(out, gold):
    """←←← 这一块你自己写 ←←←

    规则（与 `判分与判据.md` 一致，2026-11-25 统一）：
      1. 取输出里**最后一个带符号整数**（正则 `[-+]?\\d+` 的最后一次匹配），
         不找「答案：」，也不按标点切句
      2. 和 gold 的最后一个整数相等算对（gold 也按同一正则取最后一个）

    旧稿这里写的是「取最后一个『答案：』后面的内容」——和判分与判据.md 冲突，
    按那个写会和我们的分数差 20 点以上。以本 docstring 和 判分与判据.md 为准。

    返回 True / False
    """
    raise NotImplementedError("先把 judge() 写完")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bad", "fix", "mat"])
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()

    model, tok = load(a.mode)
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()][: a.limit]

    ok, details = 0, []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        gold = msgs[-1]["content"]          # 最后一条是标准答案，不喂给模型
        out = gen(model, tok, msgs[:-1])
        good = bool(judge(out, gold))
        ok += good
        details.append({"q": msgs[-2]["content"][:60], "out": out, "gold": gold, "ok": good})
        print("  %d/%d  acc=%.3f" % (i + 1, len(rows), ok / (i + 1)), flush=True)

    acc = ok / len(rows)
    print("RESULT %s %d/%d = %.1f%%" % (a.mode, ok, len(rows), 100 * acc))
    with open(os.path.join(HERE, "result-%s.csv" % a.mode), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q", "out", "gold", "ok"])
        for d in details:
            w.writerow([d["q"], d["out"].replace("\n", "⏎"), d["gold"].replace("\n", "⏎"), d["ok"]])
    with open(os.path.join(HERE, "result-%s.json" % a.mode), "w", encoding="utf-8") as f:
        json.dump({"mode": a.mode, "acc": acc, "n": len(rows), "details": details}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
