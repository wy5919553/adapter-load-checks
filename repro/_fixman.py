import io
p = "复现者手册.md"
s = io.open(p, encoding="utf-8").read()
s = s.replace("下完检查一下 `qwen2.5-0.5b/model.safetensors` 有没有 900 多兆。两个 LoRA 和题库我会直接发你，那些小。",
              "下完检查一下 `qwen2.5-0.5b/model.safetensors` 有没有 900 多兆。两个 LoRA（`lora-reason/`、`lora-know/`）和 40 道题（`replication-40.jsonl`）就在本目录，不用另要。")
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
