import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); PY=sys.executable
ENV=dict(os.environ); ENV["BASE_MODEL"]=(os.environ.get("BASE_MODEL") or (os.path.join(HERE,"models","qwen2.5-0.5b") if os.path.isdir(os.path.join(HERE,"models","qwen2.5-0.5b")) else "Qwen/Qwen2.5-0.5B-Instruct")); ENV["PYTHONIOENCODING"]="utf-8"
LOG=os.path.join(HERE,"queue_prefill_dm.log")
# (tag, cross_s, prefill)
CELLS=[("pf-step",1.0,"第一步："),("pf-neu",1.0,"答"),("pf-ans",1.0,"答案："),("base-pf-step",0.0,"第一步：")]
def log(m):
    line="[%s] %s"%(time.strftime("%H:%M:%S"),m); print(line,flush=True); open(LOG,"a",encoding="utf-8").write(line+"\n")
def run(job):
    s,name,cs,pf=job; tag="dm-%s-sys-s%d"%(name,s)
    if os.path.exists(os.path.join(HERE,"eval-reason_sys_v6-%s.json"%tag)): log("%-24s 跳过"%tag); return
    cmd=[PY,"eval_m.py","--data","reason_test_sys_v6.jsonl","--limit","120","--tag",tag,
         "--adapters","lora-vs%d-r,lora-vs%d-k"%(s,s),"--weights","0.82,0.18",
         "--combo","peftmat","--cross_s",str(cs),"--prefill",pf,"--max_new","256"]
    t0=time.time()
    p=subprocess.run(cmd,cwd=HERE,env=ENV,capture_output=True,text=True,encoding="utf-8",errors="replace")
    a=re.search(r"RESULT \S+ ([\d.]+) \(",p.stdout or ""); st=re.search(r"MODE \S+ steps=([\d.]+)",p.stdout or "")
    log("%-24s prefill=%-6s s=%.1f acc=%s steps=%s (%ss)"%(tag,pf,cs,
        round(float(a.group(1))*100,1) if a else None, st.group(1) if st else "-", round(time.time()-t0)))
def main():
    open(LOG,"w",encoding="utf-8").close()
    log("=== prefill 钉入口 %d 格 ===" % (len(CELLS)*3))
    jobs=[(s,n,c,p) for n,c,p in CELLS for s in (1,3,4)]
    with ThreadPoolExecutor(max_workers=3) as ex: list(ex.map(run,jobs))
    log("done")
if __name__=="__main__": main()
