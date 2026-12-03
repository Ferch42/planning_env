"""Summarise E2 for the page: python -m forja.base.summarize_e2 [results_dir]

Per variant: mean steps per goal position, mean steps of the 1st goal and of goals 6-15,
mean exploration steps (total), median nodes generated (total) and mean planning time (total).
Writes results/e2_resumo.json.
"""
import json
import os
import statistics as st
import sys

VARIANTS = ["hier", "hier-directed", "no-memory", "random-explore", "flat", "oracle", "kreplan", "kreplan-map", "hier-directed-map"]


def main(d):
    out = {}
    for v in VARIANTS:
        f = os.path.join(d, f"e2_{v}.json")
        if not os.path.exists(f):
            continue
        data = json.load(open(f))
        W = data["worlds"]
        n = len(W[0]["records"])
        per = [round(st.mean(w["records"][g]["steps"] for w in W), 1) for g in range(n)]
        out[v] = dict(
            worlds=len(W), finished=all(w["finished"] for w in W), goals=data["goals"], per_goal=per,
            first=per[0], later=round(st.mean(st.mean(w["records"][g]["steps"] for w in W) for g in range(5, n)), 1),
            explore=round(st.mean(sum(r["explore"] for r in w["records"]) for w in W), 1),
            nodes=round(st.median(sum(r["generated"] for r in w["records"]) for w in W)),
            plan_s=round(st.mean(sum(r["plan_seconds"] for r in w["records"]) for w in W), 1))
    json.dump(out, open(os.path.join(d, "e2_resumo.json"), "w"), indent=1)
    for v, r in out.items():
        print(v, r["first"], r["later"], r["explore"], r["nodes"], r["plan_s"], r["finished"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results"))
