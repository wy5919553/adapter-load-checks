# -*- coding: utf-8 -*-
"""eval.py 的合并方式对照版：linear / ties / cat / fp32 / f32peft / cross。

只加合并那一段，判分、抽取、提示词全部沿用 eval.py，保证和 v4 可直比。
  linear   peft 的线性合并（bf16）
  ties     peft 的符号选举（先算成全精度）
  cat      秩拼接（bf16）
  fp32     自己手算 delta，全程 fp32，最后 cast 一次（不走 peft）
  f32peft  peft 的线性合并路径，但全程 fp32，最后 cast 一次
  cross    只加 peft linear 串进来的交叉项（强度 --cross_s）

fp32 与 f32peft 的差别只在于"路径"还是"精度"：前者两者都变，后者只变精度。
"""
import argparse, json, math, os, re, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
# 不管从哪个 cwd 起，自己目录都要在 path 里（metrics 包在这里）
if HERE not in sys.path:
    sys.path.insert(0, HERE)
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_NEW = int(os.environ.get("EVAL_MAX_NEW", "128"))
# 物化那条路原来没传 attn_implementation（默认 eager），而 peft 运行时那条传了 sdpa。
# 想验证「塌是不是内核差异」就设 EVAL_ATTN=sdpa 再跑物化格。
ATTN = os.environ.get("EVAL_ATTN", "")
_ATTN_KW = {"attn_implementation": ATTN} if ATTN else {}


def load_peft_merge(adapters, weights, combo, density, device):
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
    )
    names = []
    for i, a in enumerate(adapters):
        name = f"a{i}"
        model = PeftModel.from_pretrained(model, os.path.join(HERE, a), adapter_name=name)
        names.append(name)
    kw = dict(combination_type=combo)
    if density is not None:
        kw["density"] = density
    model.add_weighted_adapter(names, weights, "merged", **kw)
    model.set_adapter("merged")
    return _to_dev(model, device), tok


def load_peft_merge_fixed(adapters, weights, combo, density, device):
    """同一条拼秩路径，但第二个及以后的适配器用 load_adapter 加载。

    原来每个都走 PeftModel.from_pretrained(peft_model, ...)：第二层会新建一个 PeftModel，
    适配器张量根本没被填进去（A 是随机初始化、B 还是全零），于是"合并"里混进了随机噪声。
    量到的证据：a0 与 safetensors 逐元素完全一致，a1 的 B 范数是 0.0000（真值是 19.18）。
    """
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
    )
    names = []
    for i, a in enumerate(adapters):
        name = f"a{i}"
        if i == 0:
            model = PeftModel.from_pretrained(model, os.path.join(HERE, a), adapter_name=name)
        else:
            model.load_adapter(os.path.join(HERE, a), adapter_name=name)
        names.append(name)
    kw = dict(combination_type=combo)
    if density is not None:
        kw["density"] = density
    model.add_weighted_adapter(names, weights, "merged", **kw)
    model.set_adapter("merged")
    return _to_dev(model, device), tok


def load_peft_merge_f32(adapters, weights, device):
    """peft 的合并路径 + fp32 精度：只改精度，不改路径。"""
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    names = []
    for i, a in enumerate(adapters):
        name = f"a{i}"
        model = PeftModel.from_pretrained(model, os.path.join(HERE, a), adapter_name=name)
        names.append(name)
    model.add_weighted_adapter(names, weights, "merged", combination_type="linear")
    model.set_adapter("merged")
    print("  merged fp32 via peft linear", flush=True)
    return _to_bf16_dev(model, device), tok


def load_peft_merge_fixed_f32(adapters, weights, device):
    """拼秩路径 + fp32 精度 + 正确装法（2026-11-27 补）。

    旧的 f32peft 用的是嵌套 PeftModel.from_pretrained 加载，第二个适配器根本没载进来
    （peft 自己会报 missing adapter keys；B 全零、A 是随机初始化）。那格量的不是精度，
    是「丢了知识适配器 + 混了随机噪声」。这里沿用 load_peft_merge_fixed 的装法，只把 dtype 换成 fp32。
    """
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    names = []
    for i, a in enumerate(adapters):
        name = f"a{i}"
        if i == 0:
            model = PeftModel.from_pretrained(model, os.path.join(HERE, a), adapter_name=name)
        else:
            model.load_adapter(os.path.join(HERE, a), adapter_name=name)
        names.append(name)
    model.add_weighted_adapter(names, weights, "merged", combination_type="linear")
    model.set_adapter("merged")
    print("  merged fp32 fixed-load via peft linear", flush=True)
    return _to_bf16_dev(model, device), tok


def load_fp32_merge_cpu(adapters, weights, device):
    """同 load_fp32_merge，但模型以 bf16 装在 CPU 上做合并，最后才搬到显卡。

    8G 卡跑 3B 的物化对照用这条：fp32 全程驻留要 12G，装不下；bf16 只占 6G，
    而 delta 在 fp32 里算、加到 bf16 权重上，精度与 load_fp32_merge 等价（合并那步 bf16/fp32
    对结果没有影响的结论见 RESULTS-判定-纠正-20261127.md）。
    """
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, **_ATTN_KW
    )
    with torch.no_grad():
        # 先把所有适配器的 delta 在 fp32 里累加，最后每个模块只往 bf16 权重上加一次。
        # 逐个适配器直接 add_ 会 round 两次：0.5+0.5 与 1.0 在 bf16 上不等价，
        # 实测差 6.7 点（3b-single 95.0 vs 3b-selffp 88.3）。
        acc = {}
        for a, w in zip(adapters, weights):
            cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
            scaling = cfg["lora_alpha"] / cfg["r"]
            sd = load_file(os.path.join(HERE, a, "adapter_model.safetensors"))
            mods = sorted({k.split(".lora_A.weight")[0] for k in sd if ".lora_A.weight" in k})
            for m in mods:
                A = sd[m + ".lora_A.weight"].to(torch.float32)
                B = sd[m + ".lora_B.weight"].to(torch.float32)
                d = (B @ A) * (scaling * w)
                acc[m] = acc[m] + d if m in acc else d
            print("  merged(cpu) %-16s w=%.3f scaling=%.1f mods=%d" % (a, w, scaling, len(mods)),
                  flush=True)
        for m, d in acc.items():
            sub = model.get_submodule(m.replace("base_model.model.", ""))
            sub.weight.add_(d.to(sub.weight.dtype))
    return _to_bf16_dev(model, device), tok


def load_fp32_merge(adapters, weights, device):
    """不经过 peft 的合并：W += sum w_i * (alpha/r) * B_i A_i，全程 fp32，最后 cast 回 bf16。"""
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    with torch.no_grad():
        for a, w in zip(adapters, weights):
            cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
            scaling = cfg["lora_alpha"] / cfg["r"]
            sd = load_file(os.path.join(HERE, a, "adapter_model.safetensors"))
            mods = set()
            for k in sd:
                if ".lora_A.weight" in k:
                    mods.add(k.split(".lora_A.weight")[0])
            for m in sorted(mods):
                A = sd[m + ".lora_A.weight"].to(torch.float32)
                B = sd[m + ".lora_B.weight"].to(torch.float32)
                path = m.replace("base_model.model.", "")
                sub = model.get_submodule(path)
                delta = (B @ A) * (scaling * w)
                sub.weight.add_(delta.to(sub.weight.dtype))
            print("  merged %-16s w=%.3f scaling=%.1f mods=%d" % (a, w, scaling, len(mods)), flush=True)
    return _to_bf16_dev(model, device), tok


def load_cross_merge(adapters, weights, s, device):
    """只把 peft linear 串进来的「交叉项」当 delta 加上去，看它单独能不能造出塌。

    peft 的 linear（读源码确认）：A_new = Σ sqrt(w_i·scaling_i)·A_i，B_new = Σ …·B_i，
    新 scaling = 1，所以前向 delta = Σ_i 2w_i·B_iA_i  +  Σ_{i≠j} sqrt(w_i sc_i)sqrt(w_j sc_j)·B_iA_j
                                  ^^^^^^^^^^^ 想要的        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 交叉项
    这里只加交叉项，强度乘 s（s=1 就是真实拼秩里交叉项的幅度）。
    """
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    sds = []
    for a, w in zip(adapters, weights):
        cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
        sds.append((load_file(os.path.join(HERE, a, "adapter_model.safetensors")),
                    cfg["lora_alpha"] / cfg["r"], w))
    mods = sorted({k.split(".lora_A.weight")[0] for k in sds[0][0] if ".lora_A.weight" in k})
    with torch.no_grad():
        for m in mods:
            As = [sd[m + ".lora_A.weight"].float() for sd, _, _ in sds]
            Bs = [sd[m + ".lora_B.weight"].float() for sd, _, _ in sds]
            cross = torch.zeros(Bs[0].shape[0], As[0].shape[1], dtype=torch.float32)
            for i, (_, sci, wi) in enumerate(sds):
                for j, (_, scj, wj) in enumerate(sds):
                    if i == j:
                        continue
                    cross += math.sqrt(wi * sci) * math.sqrt(wj * scj) * (Bs[i] @ As[j])
            path = m.replace("base_model.model.", "")
            sub = model.get_submodule(path)
            sub.weight.add_((cross * s).to(sub.weight.dtype))
    print("  cross-only s=%.2f mods=%d" % (s, len(mods)), flush=True)
    return _to_bf16_dev(model, device), tok


def load_peft_algebra_merge(adapters, weights, s, device):
    """把 peft 拼秩的「代数结果」直接物化进权重：W += Σ2w·B_iA_i + s·交叉项。

    用来把两件事拆开：坏的是这份代数（Dex + Cross），还是「运行时现算 B_new@A_new」这条路径。
      Dex   = Σ w_i·scaling_i·B_iA_i   （= fp32 物化那格）
      Cross = Σ_{i≠j} sqrt(w_i sc_i)sqrt(w_j sc_j)·B_iA_j
    """
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    sds = []
    for a, w in zip(adapters, weights):
        cfg = json.load(open(os.path.join(HERE, a, "adapter_config.json"), encoding="utf-8"))
        sds.append((load_file(os.path.join(HERE, a, "adapter_model.safetensors")),
                    cfg["lora_alpha"] / cfg["r"], w))
    mods = sorted({k.split(".lora_A.weight")[0] for k in sds[0][0] if ".lora_A.weight" in k})
    with torch.no_grad():
        for m in mods:
            As = [sd[m + ".lora_A.weight"].float() for sd, _, _ in sds]
            Bs = [sd[m + ".lora_B.weight"].float() for sd, _, _ in sds]
            total = torch.zeros(Bs[0].shape[0], As[0].shape[1], dtype=torch.float32)
            for i, (_, sci, wi) in enumerate(sds):
                total += (Bs[i] @ As[i]) * (sci * wi)
                for j, (_, scj, wj) in enumerate(sds):
                    if i == j:
                        continue
                    total += s * math.sqrt(wi * sci) * math.sqrt(wj * scj) * (Bs[i] @ As[j])
            path = m.replace("base_model.model.", "")
            sub = model.get_submodule(path)
            sub.weight.add_(total.to(sub.weight.dtype))
    print("  peft-algebra materialized s=%.2f mods=%d" % (s, len(mods)), flush=True)
    return _to_bf16_dev(model, device), tok


def load_noise_merge(adapters, weights, s, device):
    """复现昨晚那个事故：第二个适配器没加载时，合并里混进来的到底是哪一团东西。

    坏加载下：A_new = sqrt(2w1)A1 ⊕ sqrt(2w2)A2_rand（A2_rand 是随机初始化）
              B_new = sqrt(2w1)B1 ⊕ 0
    于是 delta = 2w1·B1A1 + sqrt(2w1)sqrt(2w2)·B1·A2_rand
                 ^^^^^^^^^^                ^^^^^^^^^^^^^^^^^^^^^^ 这一项是噪声
    这里只加噪声那一项，s 是强度（s=1 精确复现坏加载的噪声幅度），
    Dex 那部分由 --weights 正常加（combo 用 linfix 那种配方），方便对照。
    随机种子固定，两个模型面对同一团噪声。
    """
    from safetensors.torch import load_file
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, trust_remote_code=True, **_ATTN_KW
    )
    sd, cfg_sd = None, None
    cfg = json.load(open(os.path.join(HERE, adapters[0], "adapter_config.json"), encoding="utf-8"))
    scaling = cfg["lora_alpha"] / cfg["r"]
    r = cfg["r"]
    sd = load_file(os.path.join(HERE, adapters[0], "adapter_model.safetensors"))
    mods = sorted({k.split(".lora_A.weight")[0] for k in sd if ".lora_A.weight" in k})
    w1 = weights[0]
    w2 = weights[1] if len(weights) > 1 else 1.0 - w1
    with torch.no_grad():
        for m in mods:
            A = sd[m + ".lora_A.weight"].float()
            B = sd[m + ".lora_B.weight"].float()
            x = model.get_submodule(m.replace("base_model.model.", ""))
            # 真实那部分照常加
            x.weight.add_(((B @ A) * (scaling * w1)).to(x.weight.dtype))
            # 噪声：LoRA 的 A 初始化分布（kaiming_uniform，和 nn.Linear 一样）
            fan_in = A.shape[1]
            rand_a = (torch.rand(r, fan_in) * 2 - 1) * (1.0 / math.sqrt(fan_in))
            noise = math.sqrt(w1 * scaling) * math.sqrt(w2 * scaling) * (B @ rand_a)
            x.weight.add_((noise * s).to(x.weight.dtype))
    print("  noise-only s=%.2f mods=%d w=(%.2f,%.2f)" % (s, len(mods), w1, w2), flush=True)
    return _to_bf16_dev(model, device), tok


def _base_only(device):
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
    )
    return _to_dev(model, device), tok


def load_model(adapters, weights, device, combo="linear", density=None, cross_s=1.0):
    if not adapters:
        return _base_only(device)
    if combo == "fp32":
        return load_fp32_merge(adapters, weights, device)
    if combo == "fp32cpu":
        return load_fp32_merge_cpu(adapters, weights, device)
    if combo == "cross":
        return load_cross_merge(adapters, weights, cross_s, device)
    if combo == "noise":
        return load_noise_merge(adapters, weights, cross_s, device)
    if combo == "linfix":
        return load_peft_merge_fixed(adapters, weights, "linear", None, device)
    if combo == "tiesfix":
        # 2026-11-12：TIES 只能用「正确装法」跑。combo="ties" 走的是 load_peft_merge，
        # 第二个适配器仍在嵌套 from_pretrained 里被静默丢掉——那样量到的是加载 bug，不是 TIES。
        return load_peft_merge_fixed(adapters, weights, "ties", density or 0.5, device)
    if combo == "peftmat":
        return load_peft_algebra_merge(adapters, weights, cross_s, device)
    if combo == "f32peft":
        return load_peft_merge_f32(adapters, weights, device)
    if combo == "f32peftfix":
        return load_peft_merge_fixed_f32(adapters, weights, device)
    return load_peft_merge(adapters, weights, combo, density, device)


def build_prompt(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class _BanFirstToken(LogitsProcessor):
    """硬约束：只在第一个生成步，把指定 token 的 logit 压到 -inf。

    和 --prefill 的区别：prefill 是替你写开头（提示层），ban 是不让它写开头（解码层）。
    """

    def __init__(self, prompt_len, token_ids):
        self.prompt_len = prompt_len
        self.token_ids = token_ids

    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] == self.prompt_len:
            scores[:, self.token_ids] = -1e9
        return scores


def gen(model, tok, msgs, device, max_new=128, prefill="", ban_first=""):
    prompt = build_prompt(tok, msgs)
    if prefill:
        # 解码层施压：把 assistant 的开头钉死，让它只能从这个词往后接。
        # 提示层的 --sys 压不过适配器锁定的模式（2026-11-14 实测 0.00 步骤率），前缀可以。
        prompt = prompt + prefill
    ids = tok(prompt, return_tensors="pt").to(device)
    lps = None
    if ban_first:
        bad = []
        for w in ban_first.replace("，", ",").split(","):
            w = w.strip()
            if w:
                enc = tok.encode(w, add_special_tokens=False)
                if enc:
                    bad.append(enc[0])
        bad = sorted(set(bad))
        if bad:
            lps = [_BanFirstToken(ids["input_ids"].shape[1], bad)]
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             logits_processor=lps)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return (prefill + text) if prefill else text


ANS = re.compile(r"答案[:：]\s*([^\n]+)")
# 2026-11-09 修：题面里有「答案：后面直接跟数字」这句，小模型会在结尾把它复述一遍
# （如「最后一句应该是答案：直接跟数字」），而 extract 原来取最后一个匹配 → 真答案被判错。
# 现在优先取「答案：」后面真的是数字的那个（从后往前找），实在没有才退回最后一个匹配。
NUMHEAD = re.compile(r"^[\s*_`\\\(\)\[\]【】]*[-−]?\d")


def extract(text):
    ms = ANS.findall(text)
    if not ms:
        return None
    for m in reversed(ms):
        if NUMHEAD.match(m):
            return clean_answer(m)
    # 没有一个「答案：」后面真的跟数字（模型把题面那句复述出来了）→ 交给外层退回最后一行
    return None


def clean_answer(s):
    """去掉包裹的 markdown / LaTeX / 标点，但保留负号和数字本体。"""
    s = s.strip()
    s = re.sub(r"^[\s*_`\\\(\)\[\]【】]+", "", s)
    s = re.sub(r"[\s*_`\\\(\)\[\]【】]+$", "", s)
    return re.sub(r"[。．.，,；;！!？?、\s]", "", s)


def norm(v):
    if v is None:
        return None
    s = str(v).lower().replace(" ", "")
    s = re.sub(r"[*_`\\\(\)\[\]【】]", "", s)
    s = s.replace("−", "-")          # U+2212 减号
    s = re.sub(r"[。．.，,；;！!？?、]", "", s)
    if re.fullmatch(r"-?\d+(\.0+)?", s):
        return str(int(float(s)))
    return s


def check(pred, gold):
    p, g = norm(pred), norm(gold)
    if p is None or not g:
        return False
    if not p:
        # 2026-11-12：空串漏洞。原来走到底部 `p in g` 对空串恒为真，
        # “一个数都没抽到”会被判成“答对”（全量 19/35163 条假阳，
        # 见 RESULTS-negativescorer-20261112.md §1）。
        return False
    if p == g:
        return True
    pg = re.findall(r"-?\d+", p or "")
    gg = re.findall(r"-?\d+", gold or "")
    if pg and gg:
        return int(pg[-1]) == int(gg[-1])
    return g in p or (len(p) <= 40 and p in g)


def tail_line(text):
    lines = [l for l in (text or "").strip().split("\n") if l.strip()]
    return lines[-1] if lines else None


def grade(out, gold):
    """一处判分，eval 和 rescore 共用，免得两边口径又走散（2026-11-09）。"""
    pred = extract(out)
    if pred is None:
        pred = tail_line(out)
    return pred, check(pred, gold)


# ---- loose 口径：只看「答案对不对」，不管它有没有按格式写 ----
# 2026-11-09 加的。原因：v6 的 system 里有「答案：后面直接跟数字」这句，小模型会把它
# 原样抄成最后一行（RUNBOOK 第 5 条那个坑），于是正文里答案明明是对的，pass 却算错。
# 方案第二步要求「格式和能力分开报」，所以这里另给一条答案口径。
NUMS = re.compile(r"-?\d+(?:\.\d+)?")
CUE = re.compile(r"答案|结果|因此|所以|等于|是")


def loose_pred(text):
    """返回 (预测值, 走的哪一级)：ans=规范的答案行 / lastnum=全文最后一个数。

    2026-11-09 改过一次：原来中间还有一级「带提示词的句子」（cue），结果 1.5B 那种
    「所以，最终结果是：\n\n\\[ 559 + 198 = 757 \\]」把数字换行写在下一行，
    cue 就抓到了旁边行里的进位「1」，把对的判成错（7/120）。直接取全文最后一个数反而对。
    """
    p = extract(text)
    if p is not None:
        return p, "ans"
    ns = NUMS.findall(text or "")
    if ns:
        return ns[-1], "lastnum"
    return None, "none"


def grade_loose(out, gold):
    pred, tier = loose_pred(out)
    return pred, check(pred, gold), tier


ECHO = re.compile(r"答案[:：]\s*(后面直接跟数字|最终结果|数字|结果)")



# ---- 4bit 支持的中间层：只在大模型（8G 显存放不下 bf16）时打开 ----
_ORIG_FP = AutoModelForCausalLM.from_pretrained


def _fp_4bit(*args, **kw):
    if os.environ.get("EVAL_LOAD_4BIT") == "1":
        from transformers import BitsAndBytesConfig
        kw.pop("torch_dtype", None)
        kw.pop("device_map", None)
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        # transformers 5.22 + accelerate 1.15：dispatch_model 已不在 modeling_utils，
        # 直接用 device_map="auto" 让它自己搬（2026-11-21 实测 7B 4bit 5.6GB 可跑）
        kw["device_map"] = "auto"
        return _ORIG_FP(*args, **kw)
    return _ORIG_FP(*args, **kw)


AutoModelForCausalLM.from_pretrained = _fp_4bit

def _to_dev(model, device):
    """4bit 模型加载时已在 GPU 上，transformers 又禁止 .to()，统一走这里。"""
    if os.environ.get("EVAL_LOAD_4BIT") == "1":
        return model.eval()
    return model.to(device).eval()


def _to_bf16_dev(model, device):
    if os.environ.get("EVAL_LOAD_4BIT") == "1":
        return model.eval()
    return model.to(torch.bfloat16).to(device).eval()

def auto_lint(model, adapters):
    """装法对账：文件里的 lora_B 范数 vs 加载进模型后的范数（嵌套加载会静默丢第二个）。"""
    import math
    res = {"adapters": {}, "verdict": "PASS", "error": None}
    try:
        from safetensors.torch import load_file
        file_norm = {}
        for i, ad in enumerate(adapters):
            fp = os.path.join(HERE, ad, "adapter_model.safetensors")
            try:
                sd = load_file(fp)
                file_norm["a%d" % i] = math.sqrt(sum(
                    float(v.float().pow(2).sum()) for k, v in sd.items() if ".lora_B." in k))
            except Exception as e:
                file_norm["a%d" % i] = None
                res["error"] = "file:%s" % e
        loaded_sq = {}
        for _, mod in model.named_modules():
            lb = getattr(mod, "lora_B", None)
            if lb is None or not hasattr(lb, "items"):
                continue
            for nm, layer in lb.items():
                w = getattr(layer, "weight", None)
                if w is None:
                    continue
                loaded_sq[nm] = loaded_sq.get(nm, 0.0) + float(w.detach().float().pow(2).sum())
        for i in range(len(adapters)):
            key = "a%d" % i
            f = file_norm.get(key)
            l = math.sqrt(loaded_sq[key]) if key in loaded_sq else None
            res["adapters"][key] = {"file_B": f, "loaded_B": l}
            if f and f > 1e-9 and (l is None or l < 1e-9):
                res["verdict"] = "FAIL"
    except Exception as e:
        res["error"] = str(e)
        res["verdict"] = "ERROR"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapters", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--combo", default="linfix",
                    choices=["linear", "ties", "tiesfix", "cat", "fp32", "fp32cpu", "f32peft", "f32peftfix", "cross", "peftmat", "linfix", "noise"],
                    help="默认 linfix：同 linear 算子、正确装法。linear 会静默丢第二个 adapter，"
                         "并留下一个随机初始化的 adapter（2026-11-15 改默认值）")
    ap.add_argument("--density", type=float, default=None)
    ap.add_argument("--cross_s", type=float, default=1.0)
    ap.add_argument("--load_4bit", action="store_true", help="load base in 4bit (bitsandbytes); for 7B on 8GB")
    ap.add_argument("--sys", default="", help="临时系统指令：每条题前面插一条 system 消息")
    ap.add_argument("--prefill", default="", help="解码层施压：钉死 assistant 开头，如 '第一步：'")
    ap.add_argument("--ban_first", default="", help="硬约束：禁掉 assistant 第一个 token（逗号分隔），如 '答'")
    ap.add_argument("--pack", default="", help="题族指标包（metrics/ 下）；给了就用它判分")
    ap.add_argument("--seed", type=int, default=None,
                    help="fix RNG seed; the broken load leaves a randomly initialized adapter")
    a = ap.parse_args()
    # 防呆：没指定 --pack 时先看 gold 长什么样；不像数字答案就大声提醒（仍按算术跑，但会说）
    if not a.pack:
        _probe = []
        with open(os.path.join(HERE, a.data), encoding="utf-8") as _f:
            for _l in _f:
                if _l.strip():
                    _r = json.loads(_l)
                    _g = (_r.get("messages") or [{}])[-1].get("content", "")
                    _probe.append(bool(re.search(r"\d", _g)))
                if len(_probe) >= 20:
                    break
        if _probe and sum(_probe) / len(_probe) < 0.5:
            print("!! 这份数据的 gold 大多不含数字，不像算术题——是不是忘了 --pack？", flush=True)
            print("   （仍按算术判分继续跑，但分数很可能没意义）", flush=True)
    _pack = None
    if a.pack:
        import metrics as _met
        _pack = _met.get(a.pack)
        if _pack is None:
            print("!! 没有这个题族包：%s" % a.pack, flush=True)
            return 2
    if _pack is not None:
        print("PACK %s  →  判分来自 metrics/%s.py%s" % (a.tag, a.pack, "（自定义 judge）" if hasattr(_pack, "judge") else "（用内建判分）"), flush=True)
    else:
        print("PACK %s  →  内建算术判分（没给 --pack）" % a.tag, flush=True)
    if a.load_4bit:
        os.environ["EVAL_LOAD_4BIT"] = "1"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.seed is not None:
        import random
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        print("SEED %d" % a.seed, flush=True)
    torch.cuda.empty_cache()
    adapters = [x for x in a.adapters.split(",") if x]
    weights = [float(x) for x in a.weights.split(",")] if a.weights else [1.0] * len(adapters)
    model, tok = load_model(adapters, weights, device, a.combo, a.density, a.cross_s)
    lint = auto_lint(model, adapters) if adapters else {"verdict": "BASE"}

    rows = []
    with open(os.path.join(HERE, a.data), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows = rows[: a.limit]

    ok, details = 0, []
    for i, r in enumerate(rows):
        if r.get("q") is not None:            # 只要题面和 gold 的简写格式
            msgs = [{"role": "user", "content": r["q"]}]
            gold = str(r["gold"])
            q_show = r["q"][:40]
        else:
            msgs = r["messages"]
            gold_text = msgs[-1]["content"]
            gold = extract(gold_text)
            if gold is None:
                lines = [l for l in gold_text.strip().split("\n") if l.strip()]
                gold = lines[-1] if lines else ""
            q_show = msgs[-2]["content"][:40]
        _msgs = msgs[:-1] if r.get("q") is None else msgs
        if a.sys:
            _msgs = [{"role": "system", "content": a.sys}] + _msgs
        out = gen(model, tok, _msgs, device, a.max_new, getattr(a, "prefill", ""), getattr(a, "ban_first", ""))
        if _pack is not None and hasattr(_pack, "judge"):
            pred, good = _pack.judge(out, gold)
        else:
            pred, good = grade(out, gold)
        ok += good
        try:
            n_new = len(tok(out)["input_ids"])
        except Exception:
            n_new = 0
        truncated = n_new >= a.max_new - 2
        q_full = (r["q"] if r.get("q") is not None else msgs[-2]["content"])
        rec = {"q": q_show, "q_full": q_full, "pred": pred, "gold": gold, "ok": good, "trunc": truncated}
        if os.environ.get("EVAL_SAVE_RAW", "1") != "0":
            rec["out"] = out          # 原文默认存：要算"写没写步骤"的模式率就靠它
        details.append(rec)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(rows)} acc={ok/(i+1):.3f}", flush=True)

    acc = ok / max(1, len(rows))
    tag = a.tag or (a.combo + "-" + (a.adapters or "base"))
    short = os.path.splitext(os.path.basename(a.data))[0].replace("_test", "")
    print(f"RESULT {tag} {acc:.4f} ({ok}/{len(rows)})")

    # 顺手报一下模式：写步骤的比例。分数相同但模式不同，是两个东西（见 RESULTS-variance-sys.md）
    step = re.compile(r"第一步|步骤|首先|先算|拆成")
    outs = [d.get("out", "") for d in details]
    step_rate = sum(1 for o in outs if step.search(o)) / max(1, len(outs)) if any(outs) else None
    # 算式率：真在算，还是只写了步骤格式（今天发现它比 step_rate 敏感得多）
    import metrics as _m
    _eqpack = _m.get("arithmetic")
    eq_rate = sum(1 for o in outs if _eqpack.has_equation(o)) / max(1, len(outs)) if (any(outs) and _eqpack) else None
    if step_rate is not None:
        print(f"MODE {tag} steps={step_rate:.2f}", flush=True)
    if eq_rate is not None:
        print(f"PROC {tag} eq={eq_rate:.2f}", flush=True)

    trunc_rate = sum(1 for d in details if d.get("trunc")) / max(1, len(details))
    if trunc_rate > 0:
        print(f"TRUNC {tag} rate={trunc_rate:.2f}（这些格的分数不可用）")
    out = {"tag": tag, "dataset": short, "acc": acc, "n": len(rows), "step_rate": step_rate, "eq_rate": eq_rate,
           "trunc_rate": trunc_rate,
           "combo": a.combo, "pack": (a.pack or "builtin-arithmetic"), "weights": weights, "max_new": a.max_new, "lint": lint, "details": details}
    path = os.path.join(HERE, f"eval-{short}-{tag.replace(',', '_').replace('.', 'p')}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", path)

    # 跑完顺手探一下：有问题就在结果旁边留 .warn（不判定、不改分）
    try:
        import watch_probe
        _r = watch_probe.check(path, pack=(a.pack or "arithmetic"))
        for _w in (_r.get("warn") or []):
            print("PROBE %s %s" % (tag, _w), flush=True)
        if _r.get("warn"):
            with open(path + ".warn", "w", encoding="utf-8") as _fh:
                _fh.write("acc=%s n=%s\n" % (acc, len(rows)))
                for _w in _r["warn"]:
                    _fh.write("- " + _w + "\n")
    except Exception as _e:
        print("PROBE 失败 %s" % _e, flush=True)


if __name__ == "__main__":
    main()


