# -*- coding: utf-8 -*-
"""坏装法到底留下了什么：一个"每次都不一样"的空壳适配器。

现象：把已经装过适配器的 PeftModel 再喂给 PeftModel.from_pretrained 装第二个，
key 全对不上、strict=False 跳过，第二个适配器停在**初始化状态**——
LoRA 的 B 是零，但 A 是**随机初始化**的。

后果：
  · 只看 B 范数，它确实是 0（"没装上"）
  · 但 A 不是零，`add_weighted_adapter` 合并时会把它当真实权重混进去
  · 而这个 A 每次进程启动都不一样 → 同一个脚本、同一份文件，跑出的是**不同的模型**

这个脚本两件事都做，CPU、几十秒、不下载任何东西：
  1. 同一个进程里建两次，看 a1 的参数是不是一样（同 seed 一样，不同 seed 不一样）
  2. 打印 a1 的 A 范数 / B 范数，说明"B 为零 ≠ 这一路是空的"

用法：
  python repro_random_init_leak.py
"""
import hashlib
import os
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM


def make_base(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256)
    return Qwen2ForCausalLM(cfg).eval()


def make_adapter(path, seed):
    """造一个"训练过"的适配器：A、B 都随机填上，B 不是零。"""
    torch.manual_seed(seed)
    m = get_peft_model(make_base(seed), LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in m.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                p.copy_(torch.randn_like(p) * 0.02)
    os.makedirs(path, exist_ok=True)
    m.save_pretrained(path)
    return path


def digest(m, adapter="a1"):
    h = hashlib.sha256()
    a = b = 0.0
    n = 0
    for name, p in m.named_parameters():
        if adapter in name and (".lora_A." in name or ".lora_B." in name):
            h.update(name.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
            if ".lora_A." in name:
                a += float(p.detach().float().pow(2).sum())
            else:
                b += float(p.detach().float().pow(2).sum())
            n += 1
    return h.hexdigest()[:16], a ** 0.5, b ** 0.5, n


def bad_load(a0, a1, seed):
    torch.manual_seed(seed)
    base = make_base(seed)
    m = PeftModel.from_pretrained(base, a0, adapter_name="a0")
    m = PeftModel.from_pretrained(m, a1, adapter_name="a1")   # <- 坏装法
    return m


def good_load(a0, a1, seed):
    torch.manual_seed(seed)
    base = make_base(seed)
    m = PeftModel.from_pretrained(base, a0, adapter_name="a0")
    m.load_adapter(a1, adapter_name="a1")                     # <- 正确装法
    return m


def main():
    tmp = tempfile.mkdtemp(prefix="leak-")
    a0 = make_adapter(os.path.join(tmp, "a0"), 1)
    a1 = make_adapter(os.path.join(tmp, "a1"), 2)
    disk = digest(PeftModel.from_pretrained(make_base(0), a1, adapter_name="a1"))
    print("磁盘上 a1:           A=%.4f B=%.4f  (%d 个张量)" % (disk[1], disk[2], disk[3]))

    print("\n== 坏装法 ==")
    d1 = digest(bad_load(a0, a1, 0))
    d2 = digest(bad_load(a0, a1, 0))
    d3 = digest(bad_load(a0, a1, 7))
    print("  A=%.4f B=%.4f   同 seed 两次 digest %s / %s  -> %s"
          % (d1[1], d1[2], d1[0], d2[0], "一致" if d1[0] == d2[0] else "不一致"))
    print("  换 seed digest %s  -> %s" % (d3[0], "一致" if d3[0] == d1[0] else "不一致"))

    print("\n== 正确装法 ==")
    g1 = digest(good_load(a0, a1, 0))
    g2 = digest(good_load(a0, a1, 0))
    print("  A=%.4f B=%.4f   两次 digest %s / %s  -> %s"
          % (g1[1], g1[2], g1[0], g2[0], "一致" if g1[0] == g2[0] else "不一致"))

    print("\n结论：")
    print("  坏装法的 B 是 0（看起来'没装上'），但 A 不是零，而且它来自随机初始化——")
    print("  同一个进程、同一个 seed 才复现；不固定种子，每次都是一个新模型。")
    print("  正确装法读的是磁盘上的文件，A 和 B 都等于 %.4f / %.4f。" % (g1[1], g1[2]))


if __name__ == "__main__":
    main()
