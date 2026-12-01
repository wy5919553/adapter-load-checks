# -*- coding: utf-8 -*-
"""验新架构：把两个已训 LoRA 装进差分模块的两个分支，只让 (g, d) 学。

delta = g·clean + d·cross
      = (c1)·B_r(A_r h) + (c2)·B_k(A_k h) + (c3)·B_r(A_k h) + (c4)·B_k(A_r h)
  c1 = g·0.82·sc_r + d·q      c2 = g·0.18·sc_k + d·q
  c3 = c4 = d·q               q = sqrt(0.82·sc_r · 0.18·sc_k)

四个分支的因子全部冻住，只有 (g, d) 两个标量有梯度。训完在 reason_test_sys_v6 上评：
  (1, 0) 应等于物化那一档（96.7）
  (1, 1) 应等于 peft linear 那一档（77）
  (g*, d*) 是模型自己学的配比
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.environ.get("BASE_MODEL", os.path.join(HERE, "models", "qwen2.5-0.5b"))
W_R, W_K = 0.82, 0.18


def load_branch(a):
    from safetensors.torch import load_file as _lf
    cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
    sd = _lf(os.path.join(HERE, a, "adapter_model.safetensors"))
    return sd, cfg["lora_alpha"] / cfg["r"]


class DiffLinear(torch.nn.Module):
    """y = W0 x + delta(g, d)，四个低秩分支，只有 g/d 可学。"""

    def __init__(self, base, Ar, Br, Ak, Bk, sc_r, sc_k, gd):
        super().__init__()
        self.base = base
        self.register_buffer("Ar", Ar)
        self.register_buffer("Br", Br)
        self.register_buffer("Ak", Ak)
        self.register_buffer("Bk", Bk)
        self.sc_r, self.sc_k = sc_r, sc_k
        self.q = math.sqrt(W_R * sc_r * W_K * sc_k)
        self.gd = gd          # shared [g, d]，requires_grad

    def forward(self, x):
        g, d = self.gd[0], self.gd[1]
        xf = x.float()                       # 因子存 fp32，前向也在 fp32 里算，最后 cast 回去
        zr = xf @ self.Ar.T
        zk = xf @ self.Ak.T
        c1 = g * W_R * self.sc_r + d * self.q
        c2 = g * W_K * self.sc_k + d * self.q
        c3 = d * self.q
        out = c1 * (zr @ self.Br.T) + c2 * (zk @ self.Bk.T) + c3 * (zr @ self.Bk.T) + c3 * (zk @ self.Br.T)
        return self.base(x) + out.to(x.dtype)   # 走原模块，别漏 bias（Qwen2 的 qkv 有 bias）


def attach(model, sd_r, sc_r, sd_k, sc_k, gd):
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd_r if ".lora_A.weight" in k})
    n = 0
    for m in mods:
        path = m.replace("base_model.model.", "")
        sub = model.get_submodule(path)
        Ar = sd_r[m + ".lora_A.weight"].float().requires_grad_(False)
        Br = sd_r[m + ".lora_B.weight"].float().requires_grad_(False)
        Ak = sd_k[m + ".lora_A.weight"].float().requires_grad_(False)
        Bk = sd_k[m + ".lora_B.weight"].float().requires_grad_(False)
        base = sub
        new = DiffLinear(base, Ar, Br, Ak, Bk, sc_r, sc_k, gd)
        parent = model.get_submodule(path.rsplit(".", 1)[0])
        setattr(parent, path.rsplit(".", 1)[1], new)
        n += 1
    return n


def rows(path, limit=0):
    out = []
    with open(os.path.join(HERE, path), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out[:limit] if limit else out


def train(gd, model, tok, device, files, steps, bs=1, lr=0.05, max_len=384):
    data = []
    for fn in files:
        data += rows(fn)
    opt = torch.optim.Adam([gd], lr=lr)
    model.train()
    for i in range(steps):
        batch = [data[j % len(data)] for j in range(i * bs, i * bs + bs)]
        losses = []
        for r in batch:
            msgs = r["messages"]
            ids = tok.apply_chat_template(msgs, tokenize=True)[:max_len]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
            labels = list(ids)
            for j in range(min(len(prompt), len(ids))):
                labels[j] = -100
            t = torch.tensor([ids]).to(device)
            lb = torch.tensor([labels]).to(device)
            out = model(input_ids=t, labels=lb)
            losses.append(out.loss)
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (i + 1) % 20 == 0 or i == 0:
            print("  step %4d  loss=%.4f  g=%.4f d=%.4f" % (i + 1, loss.item(), gd[0].item(), gd[1].item()), flush=True)
    return gd.detach().cpu().numpy().tolist()


def evaluate(gd, model, tok, device, data, tag, g, d, limit=120):
    import eval_m
    gd.data[0] = g; gd.data[1] = d
    model.eval()
    ok = 0
    step_re = eval_m.step if hasattr(eval_m, "step") else None
    import re
    step = re.compile(r"第一步|步骤|首先|先算|拆成")
    outs = []
    with torch.no_grad():
        for i, r in enumerate(data[:limit]):
            if r.get("q") is not None:
                msgs = [{"role": "user", "content": r["q"]}]
                gold = str(r["gold"])
            else:
                msgs = r["messages"]
                gold = eval_m.extract(msgs[-1]["content"]) or ""
                msgs = msgs[:-1]
            out = eval_m.gen(model, tok, msgs, device, 256)
            outs.append(out)
            pred, good = eval_m.grade(out, gold)
            ok += good
    st = sum(1 for o in outs if step.search(o)) / len(outs)
    print("RESULT %-14s g=%.3f d=%.3f  acc=%.1f  steps=%.2f" % (tag, g, d, ok / len(outs) * 100, st), flush=True)
    return ok / len(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--d", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--train_files", default="reason_train_v6.jsonl,know_train_v6.jsonl")
    ap.add_argument("--no_train", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True, attn_implementation="sdpa")
    sdr, scr = load_branch("lora-vs1-r")
    sdk, sck = load_branch("lora-vs1-k")
    gd = torch.tensor([a.g, a.d], dtype=torch.float32, requires_grad=True)
    n = attach(model, sdr, scr, sdk, sck, gd)
    model = model.to(device)
    gd.data = gd.data.to(device)
    print("挂上 %d 个差分模块，初始 g=%.2f d=%.2f" % (n, a.g, a.d), flush=True)

    if not a.no_train:
        t0 = time.time()
        gf, df = train(gd, model, tok, device, a.train_files.split(","), a.steps, lr=a.lr)
        print("训练完 g=%.4f d=%.4f（%.0fs）" % (gf, df, time.time() - t0), flush=True)
        json.dump({"g": gf, "d": df, "steps": a.steps, "lr": a.lr},
                  open(os.path.join(HERE, "diff-trained-params.json"), "w"), ensure_ascii=False, indent=1)

    test = rows("reason_test_sys_v6.jsonl")
    evaluate(gd, model, tok, device, test, "物化(g1,d0)", 1.0, 0.0, a.limit)
    evaluate(gd, model, tok, device, test, "DM(g1,d1)", 1.0, 1.0, a.limit)
    p = os.path.join(HERE, "diff-trained-params.json")
    if os.path.exists(p):
        j = json.load(open(p))
        evaluate(gd, model, tok, device, test, "学到的", j["g"], j["d"], a.limit)


if __name__ == "__main__":
    main()
