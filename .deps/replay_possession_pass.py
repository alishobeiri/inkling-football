"""Measure keeping the ball through the next pass, including square passes and returns."""
from collections import Counter
import json
from pathlib import Path
import sys

from branch_return_run import collect
from circulation import pressure
from evaluate_inkling import DecisionCache
from match_store import save
from possession_pass import route
from protected_pass import support
from replay_risky_regains import CACHE,LATEST,OUT as PROJECT,PARENT,SPAN,engine,groups

OUT=PROJECT/"possession-pass"
MODES=("usual","clear","pass","keep","keep_two")


def keep_points(g,points,stage):
    rows=g["decisions"]
    if stage!="settled":
        return {i:dict(f,keep=route(rows[i]["state"])) for i,f in points.items()}
    seen=set()
    last=-SPAN
    for i in range(4,len(rows)-SPAN):
        s=rows[i]["state"]
        n=s["active"]
        if (i//1000 in seen or i-last<SPAN or not n or s["score"][0]<=s["score"][1]
                or not -.65<s["ball"][0]<.65 or not all(r["state"]["mode"]=="normal"
                and r["state"]["score"]==s["score"] and r["state"]["possession"]==[0,n] and r["state"]["active"]==n
                for r in rows[i-4:i+1]) or not 4<pressure(s)<14 or
                any(r.get("reply") in ("h","l","s","p") for r in rows[i-4:i])):
            continue
        keep=route(s)
        normal=support(s,rows[i-1]["state"])
        if not keep or not normal or not normal[2]:
            continue
        points[i]=dict(shirt=n,target=normal[2],aim=normal[1],clear=True,wide="9" if s["ball"][1]<0 else "3",keep=keep)
        seen.add(i//1000)
        last=i
    return points


def summarize(rows):
    totals={m:Counter() for m in MODES}
    targets=Counter()
    for r in rows:
        f=r["facts"]["keep"]
        if f:
            targets.update(route=1,backward=f["dx"]<-3,square=-3<=f["dx"]<=3,forward=f["dx"]>3,
                           different_from_original_outlet=f["target"]!=r["facts"]["target"])
        for m,v in r["outcomes"].items():
            totals[m].update(cases=1,teammate=isinstance(v["other"],int),**{k:v[k] for k in
                ("two","five","two_passes","passes","gf","ga","offered_second")})
            for k in ("intended_first","intended_second"):
                totals[m][k]+=v.get(k,False)
    return dict(totals=totals,targets=targets)


if __name__=="__main__" and sys.argv[1:2]==["--engine"]:
    engine(Path(sys.argv[2]),sys.argv[3],possession=True)
elif __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts={"four-goals":sorted(LATEST.glob("match-*.json")),
             "development":sets["train"][:40],"settled":sets["train"][40:80],"confirmation":sets["test"]}
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},method=(
        "Compare the same native starting positions with regular play, the wide loft, the initial targeted "
        "short pass, and a short pass selected for receiver space, lane clearance and a second selectable "
        "outlet. No reward for moving upfield. Compare one pass with rechecking for a second safe pass upon "
        "the intended teammate gaining control. Without an outlet use the original player. Record actual "
        "pass completions, uninterrupted team possession at two and five seconds, and the fifteen-second score. "
        "Resolve a moving loose ball at a measurement time to the next team in control. Stoppages and score "
        "changes end the possession. Test risky defensive regains and separately settled midfield possessions "
        "while leading, with up to three settled possessions per game.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,paths in cohorts.items():
            rows=collect(paths,stage,cache,OUT,__file__)
            if stage!="settled":
                for path in paths:
                    old=json.loads((PROJECT/stage/path.name.replace("match","seed")).read_text())["records"]
                    new=[r for r in rows if r["seed"]==int(path.stem.removeprefix("match-"))]
                    assert [r["tick"] for r in old]==[r["tick"] for r in new]
                    for a,b in zip(old,new):
                        for m in ("usual","clear","pass"):
                            assert all(a["outcomes"][m][k]==b["outcomes"][m][k] for k in ("gf","ga","other","tick"))
            result=summarize(rows)
            result["with_route"]=summarize([r for r in rows if r["facts"]["keep"]])
            save(OUT/(stage+".json"),result)
            print(stage,{m:[v[k] for k in ("cases","two","five","two_passes","gf","ga")] for m,v in result["totals"].items()},
                  result["targets"],flush=True)
    finally:
        cache.db.close()
