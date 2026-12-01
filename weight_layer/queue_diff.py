# -*- coding: utf-8 -*-
"""差分旋钮：把交叉项当连续剂量来扫，先扫没人测过的三块。

peftmat 的代数（eval_m.py 里 load_peft_algebra_merge）：
    W += Σ w_i·sc_i·B_iA_i  +  s·Σ_{i≠j}√(w_i sc_i w_j sc_j)·B_iA_j
       =  clean（g=1）       +  s · cross

所以 s 就是 d（干净项不动，只动交叉项），负号也照收。已测过 s=0/0.25/0.5/0.75/1/1.5
（96.7/96.4/94.2/86.4/77.0/65.8，步骤率同步归零）。这次补：

    s = -0.5   干净减半个交叉项
    s = -1.0   clean - cross（= 差模那一路，M-）
    s = +2.0   过 1.5 之后是地板还是继续掉
    cross-only 只有交叉项、没有干净项（clean=0）

2 个适配器：lora-vs{1,3,4}-r 推理 + -k 知识，k=0.18，120 条，sys 题面，3 seed。
"""
import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ)
ENV["BASE_MODEL"] = (os.environ.get("BASE_MODEL") or (os.path.join(HERE, "models", "qwen2.5-0.5b") if os.path.isdir(os.path.join(HERE, "models", "qwen2.5-0.5b")) else "Qwen/Qwen2.5-0.5B-Instruct"))
ENV["PYTHONIOENCODING"] = "utf-8"
LOG = os.path.join(HERE, "queue_diff.log")

SEEDS = (1, 3, 4)
W_R, W_K = 0.82, 0.18

# (tag 后缀, combo, cross_s)
CELLS = [
    ("dm-neg05", "peftmat", -0.5),
    ("dm-neg1", "peftmat", -1.0),
    ("dm-c2", "peftmat", 2.0),
    ("dm-xonly", "cross", 1.0),
]


def log(m):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
    print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def run(job):
    s, name, combo, cross_s = job
    tag = "diff-sys-s%d-%s" % (s, name)
    path = os.path.join(HERE, "eval-reason_sys_v6-%s.json" % tag)
    if os.path.exists(path):
        log("%-34s 已存在，跳过" % tag)
        return
    cmd = [PY, "eval_m.py", "--data", "reason_test_sys_v6.jsonl", "--limit", "120",
           "--tag", tag,
           "--adapters", "lora-vs%d-r,lora-vs%d-k" % (s, s),
           "--weights", "%.2f,%.2f" % (W_R, W_K),
           "--combo", combo, "--cross_s", str(cross_s), "--max_new", "256"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    acc = re.search(r"RESULT \S+ ([\d.]+) \(", p.stdout or "")
    steps = re.search(r"MODE \S+ steps=([\d.]+)", p.stdout or "")
    log("%-34s acc=%s steps=%s (%ss)" % (
        tag,
        round(float(acc.group(1)) * 100, 1) if acc else None,
        steps.group(1) if steps else "-",
        round(time.time() - t0)))
    if not acc:
        log("  STDERR " + (p.stderr or "")[-400:].replace("\n", " | "))


def main():
    open(LOG, "w", encoding="utf-8").close()
    jobs = [(s, n, c, x) for n, c, x in CELLS for s in SEEDS]
    log("=== 差分剂量 %d 格（%d 个种子 × %d 种剂量），3 路并行 ===" % (len(jobs), len(SEEDS), len(CELLS)))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(run, jobs))
    log("done，总用时 %.1f 分钟" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
