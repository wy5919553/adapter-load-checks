# -*- coding: utf-8 -*-
"""量级对照：把干净项整体放大到和 clean+s·cross 同样的范数，交叉项设 0。

clean+s·cross 的范数比：s=1 -> 1.534x, s=2 -> 2.093x, s=-1 -> 0.568x
所以三格直接用 weights = (0.82,0.18)*倍数, cross_s=0。
如果这三格跟对应剂量格一样掉、一样不写步骤，那"交叉项"就只是"幅度"的代理。
"""
import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ); ENV["BASE_MODEL"] = (os.environ.get("BASE_MODEL") or (os.path.join(HERE, "models", "qwen2.5-0.5b") if os.path.isdir(os.path.join(HERE, "models", "qwen2.5-0.5b")) else "Qwen/Qwen2.5-0.5B-Instruct")); ENV["PYTHONIOENCODING"] = "utf-8"
LOG = os.path.join(HERE, "queue_diff2.log")
SEEDS = (1, 3, 4)
CELLS = [("nm-153", 1.534), ("nm-209", 2.093), ("nm-057", 0.568)]
def log(m):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")
def run(job):
    s, name, mult = job
    tag = "diff-sys-s%d-%s" % (s, name)
    if os.path.exists(os.path.join(HERE, "eval-reason_sys_v6-%s.json" % tag)):
        log("%-28s 跳过" % tag); return
    cmd = [PY, "eval_m.py", "--data", "reason_test_sys_v6.jsonl", "--limit", "120", "--tag", tag,
           "--adapters", "lora-vs%d-r,lora-vs%d-k" % (s, s),
           "--weights", "%.4f,%.4f" % (0.82*mult, 0.18*mult),
           "--combo", "peftmat", "--cross_s", "0.0", "--max_new", "256"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    acc = re.search(r"RESULT \S+ ([\d.]+) \(", p.stdout or "")
    st = re.search(r"MODE \S+ steps=([\d.]+)", p.stdout or "")
    log("%-28s acc=%s steps=%s (%ss)" % (tag, round(float(acc.group(1))*100,1) if acc else None,
                                          st.group(1) if st else "-", round(time.time()-t0)))
def main():
    open(LOG, "w", encoding="utf-8").close()
    jobs = [(s, n, m) for s in SEEDS for n, m in CELLS]
    log("=== 量级对照 %d 格 ===" % len(jobs))
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(run, jobs))
    log("done")
if __name__ == "__main__":
    main()
