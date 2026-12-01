# -*- coding: utf-8 -*-
"""跑你那版：delta = n1*(h1+h2) + n2*(h1-h2) = (n1+n2)h1 + (n1-n2)h2。
两个分支就是从 r/k 适配器装进来的，只是把权重换成 (n1+n2, n1-n2)，交叉项为 0。
"""
import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
ENV = dict(os.environ); ENV["BASE_MODEL"]=(os.environ.get("BASE_MODEL") or (os.path.join(HERE,"models","qwen2.5-0.5b") if os.path.isdir(os.path.join(HERE,"models","qwen2.5-0.5b")) else "Qwen/Qwen2.5-0.5B-Instruct")); ENV["PYTHONIOENCODING"]="utf-8"
LOG = os.path.join(HERE, "queue_ours.log")
CELLS = [("init-n05d01", 0.5, 0.1), ("n05d05", 0.5, 0.5), ("n05d-05", 0.5, -0.5), ("n045d045", 0.41, 0.41)]
def log(m):
    line="[%s] %s" % (time.strftime("%H:%M:%S"), m); print(line, flush=True)
    open(LOG,"a",encoding="utf-8").write(line+"\n")
def run(job):
    s, name, n1, n2 = job
    tag = "ours-sys-s%d-%s" % (s, name)
    if os.path.exists(os.path.join(HERE,"eval-reason_sys_v6-%s.json"%tag)): log("%-26s 跳过"%tag); return
    w1, w2 = n1+n2, n1-n2
    cmd=[PY,"eval_m.py","--data","reason_test_sys_v6.jsonl","--limit","120","--tag",tag,
         "--adapters","lora-vs%d-r,lora-vs%d-k"%(s,s),
         "--weights","%.4f,%.4f"%(w1,w2),"--combo","peftmat","--cross_s","0.0","--max_new","256"]
    t0=time.time()
    p=subprocess.run(cmd,cwd=HERE,env=ENV,capture_output=True,text=True,encoding="utf-8",errors="replace")
    a=re.search(r"RESULT \S+ ([\d.]+) \(",p.stdout or ""); st=re.search(r"MODE \S+ steps=([\d.]+)",p.stdout or "")
    log("%-26s n1=%.2f n2=%.2f -> w=(%.2f,%.2f) acc=%s steps=%s (%ss)" % (tag,n1,n2,w1,w2,
        round(float(a.group(1))*100,1) if a else None, st.group(1) if st else "-", round(time.time()-t0)))
def main():
    open(LOG,"w",encoding="utf-8").close()
    jobs=[(s,n,x,y) for n,x,y in CELLS for s in (1,3,4)]
    log("=== 你那版 %d 格 ===" % len(jobs))
    with ThreadPoolExecutor(max_workers=3) as ex: list(ex.map(run,jobs))
    log("done")
if __name__=="__main__": main()
