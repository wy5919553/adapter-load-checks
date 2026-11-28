# -*- coding: utf-8 -*-
"""顺序体检：装法 → 环境纯净 →（给了权重才查）权重纯净 → 三查。

前一项不过，后面那几项不用查——上游错了，下游的数没有意义。
"""
from __future__ import annotations


def run_all(base, adapters, weights=None, outfile=None, train=None,
            merged_name="merged", combination="linear", dtype="auto"):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    from .installed import _disk_bnorm
    from .purity import env_purity, weight_purity
    from .core import load_records, report

    rep = {"steps": []}
    names = ["a%d" % i for i in range(len(adapters))]

    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    m = PeftModel.from_pretrained(m, adapters[0], adapter_name=names[0])
    for i, a in enumerate(adapters[1:], 1):
        m.load_adapter(a, adapter_name=names[i])

    # 1) 装法：每个适配器的模型内 B 范数 vs 磁盘
    install_ok = True
    rows = []
    for adir, nm in zip(adapters, names):
        d = _disk_bnorm(adir)
        got = sum(float(p.detach().float().pow(2).sum())
                  for n, p in m.named_parameters() if "lora_B" in n and nm in n) ** 0.5
        ok = d > 0 and abs(got - d) <= max(1e-3, 0.01 * d)
        install_ok = install_ok and ok
        rows.append({"adapter": nm, "disk": d, "model": got, "ok": ok})
    rep["steps"].append({"name": "装法", "ok": install_ok, "detail": rows})
    if not install_ok:
        rep["stopped_at"] = "装法"
        return rep

    # 2) 环境纯净：模型里只该有这几个 adapter
    ep = env_purity(m, names)
    rep["steps"].append({"name": "环境纯净", "ok": ep["ok"], "detail": ep})
    if not ep["ok"]:
        rep["stopped_at"] = "环境纯净"
        return rep

    # 3) 权重纯净：只有真的做了合并才查；没给权重就跳过，不能拿空列表去合并
    if weights:
        m.add_weighted_adapter(names, list(weights), merged_name, combination_type=combination)
        wp = weight_purity(m, adapters, list(weights), merged_name, combination_type=combination)
        rep["steps"].append({"name": "权重纯净", "ok": wp["ok"], "detail": wp})
        if not wp["ok"]:
            rep["stopped_at"] = "权重纯净"
            return rep
    else:
        rep["steps"].append({"name": "权重纯净", "ok": True, "skipped": True,
                             "detail": {"note": "没有给合并权重，跳过（只查装法/环境/三查）"}})

    # 4) 三查（可选）
    if outfile:
        records = load_records(outfile)
        tr = []
        for t in (train or []):
            try:
                for r in load_records(t):
                    tr.append(r.get("q") or r.get("text") or "")
            except Exception:
                with open(t, encoding="utf-8-sig") as f:
                    tr.extend(line.strip() for line in f if line.strip())
        rp = report(records, tr, path=outfile)
        rep["steps"].append({"name": "三查", "ok": rp["verdict"]["worst"] == "ok", "detail": rp})
    return rep


def print_all(rep):
    mark = {True: "[ok]", False: "[xx]"}
    for st in rep["steps"]:
        print("%s" % mark[st["ok"]], st["name"])
        d = st["detail"]
        if st["name"] == "装法":
            for r in d:
                print("    %s：磁盘 %.4f / 模型内 %.4f" % (r["adapter"], r["disk"], r["model"]))
        elif st["name"] == "环境纯净":
            print("    " + d["note"])
        elif st["name"] == "权重纯净":
            print("    " + d["note"])
        elif st["name"] == "三查":
            print("    判分 %s / 模式 %s / 污染 %s / 保真 %s"
                  % (d["verdict"]["scoring"], d["verdict"]["mode"],
                     d["verdict"]["contam"], d["verdict"].get("fid", "na")))
    if rep.get("stopped_at"):
        print("\n在「%s」停下——上游不过，后面的检查没有意义。" % rep["stopped_at"])
    else:
        bad = [st["name"] for st in rep["steps"] if not st["ok"]]
        if bad:
            print("\n总判定：不通过（%s）" % "、".join(bad))
        else:
            print("\n总判定：通过")
