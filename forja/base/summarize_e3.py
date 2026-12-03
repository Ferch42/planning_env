"""Resume o E3 para a página: python -m forja.base.summarize_e3"""
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(__file__)
data = json.load(open(os.path.join(HERE, "results", "e3_contingente.json")))
rows, meta = (data["rows"], data["meta"]) if isinstance(data, dict) else (data, {})
G = defaultdict(list)
for r in rows:
    G[r["k"]].append(r)


def med(v):
    return round(st.median(v)) if v else None


out = dict(meta=meta, ks=[], copt=[], cany=[], steps={}, gen={}, csem=[])
for k, rs in sorted(G.items()):
    out["ks"].append(k)
    for key, name in (("copt", "C-ótimo"), ("cany", "C-qualquer")):
        ok = [r[name] for r in rs if r[name].get("exists")]
        to = [r[name] for r in rs if r[name].get("exists") is None and not r[name].get("skipped")]
        sk = sum(1 for r in rs if r[name].get("skipped"))
        out[key].append(dict(
            solved=len(ok), n=len(rs), timeouts=len(to), skipped=sk,
            policy=med([o["policy"] for o in ok]),
            gen=med([o.get("generated", 0) for o in ok]),
            states=med([o.get("states", 0) for o in ok]),
            gen_timeout=med([o.get("generated", 0) for o in to]),
            exp=med([o.get("expanded", 0) for o in ok]),
            stopped_wall=sum(1 for o in to if o.get("stopped_by") == "wall"),
            worst=round(st.mean([o["worst"] for o in ok]), 1) if ok else None,
            secs=round(st.mean([o["seconds"] for o in ok]), 2) if ok else None,
            real=round(st.mean([o["realized"] for o in ok]), 1) if ok else None))
    for name in ("proposta", "proposta-dirigida", "oráculo", "k-replanner"):
        if name not in rs[0]:
            continue
        out["steps"].setdefault(name, []).append(round(st.mean(r[name]["steps"] for r in rs), 1))
        out["gen"].setdefault(name, []).append(med([r[name].get("generated", 0) for r in rs]))
    if "k-replanner" in rs[0]:
        out.setdefault("kre", {}).setdefault("plan_s", []).append(round(st.mean(r["k-replanner"]["plan_seconds"] for r in rs), 2))
        out["kre"].setdefault("replans", []).append(round(st.mean(r["k-replanner"]["replans"] for r in rs), 2))
        out["kre"].setdefault("hit_limit", []).append(sum(1 for r in rs if r["k-replanner"]["explore"] > 0))
    out["steps"].setdefault("plan_s", []).append(round(st.mean(r["proposta-dirigida"]["plan_seconds"] for r in rs), 3))
    out["csem"].append(sum(1 for r in rs if r["C-sem"]["exists"]))
json.dump(out, open(os.path.join(HERE, "results", "e3_resumo.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
