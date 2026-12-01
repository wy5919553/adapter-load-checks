# -*- coding: utf-8 -*-
"""评一个已经合并好的完整模型目录（不是适配器）。

用法: python eval_merged.py --model merged-ab-s1 --limit 120 --seed 1
"""
import argparse, json, os, re, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer
import eval_m

HERE = os.path.dirname(os.path.abspath(__file__))
step = re.compile(r"第一步|步骤|首先|先算|拆成")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--seed", default="1")
    ap.add_argument("--data", default="reason_test_sys_v6.jsonl")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = a.model if os.path.isabs(a.model) else os.path.join(HERE, a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True, attn_implementation="sdpa")
    model = model.to(device).eval()

    rows = [json.loads(l) for l in open(os.path.join(HERE, a.data), encoding="utf-8") if l.strip()][: a.limit]
    ok, outs = 0, []
    with torch.no_grad():
        for r in rows:
            if r.get("q") is not None:
                msgs = [{"role": "user", "content": r["q"]}]
                gold = str(r["gold"])
            else:
                msgs = r["messages"][:-1]
                _g = r["messages"][-1]["content"]
                gold = eval_m.extract(_g)
                if gold is None:                      # 跟 eval_m.main 一样：抽不到就取最后一行
                    _lines = [l for l in _g.strip().split("\n") if l.strip()]
                    gold = _lines[-1] if _lines else ""
            out = eval_m.gen(model, tok, msgs, device, 256)
            outs.append(out)
            ok += eval_m.grade(out, gold)[1]
    n = len(rows)
    print("RESULT %-18s seed=%s acc=%.1f steps=%.2f" % (
        os.path.basename(path), a.seed, ok / n * 100, sum(1 for o in outs if step.search(o)) / n), flush=True)


if __name__ == "__main__":
    main()
