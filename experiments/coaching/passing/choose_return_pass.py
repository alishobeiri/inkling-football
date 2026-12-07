"""Find a football situation where a return pass improves scoring as well as reaching its runner."""
from collections import Counter
import json
import sys

from branch_return_run import CACHE, OUT, PARENT, ROOT, collect, groups
from evaluate_inkling import DecisionCache
from match_store import load_match,save


def qualifies(r,minimum):
    return (r["windows"]>=minimum and r["returns"]>r["usual_returns"] and r["ga"]<=r["usual_ga"]
            and r["gf"]>=r["usual_gf"] and (r["ga"]<r["usual_ga"] or r["gf"]>r["usual_gf"]))


def accepts(c,rule):
    if rule == "ahead":
        return c["forward"]>=0
    if rule == "under_pressure":
        return c["pressure"]<=3.5
    if rule == "own_half":
        return c["ball_x"]<0
    if rule == "outside_final_third":
        return c["ball_x"]<.34
    if rule == "central_midfield":
        return -.34<c["ball_x"]<.34 and c["width"]<15
    if rule == "ahead_under_pressure":
        return c["forward"]>=0 and c["pressure"]<=5
    raise ValueError(rule)


def assess(cases,mode,rule):
    c = Counter()
    for r in cases:
        if accepts(r,rule):
            a,b = r["outcomes"][mode],r["outcomes"]["usual"]
            c.update(windows=1,returns=a["first"]=="return",usual_returns=b["first"]=="return",
                     gf=a["gf"],usual_gf=b["gf"],ga=a["ga"],usual_ga=b["ga"])
    return c


def positions(paths,group):
    records = []
    for p in paths:
        results = json.loads((OUT/group/p.name.replace("match-","seed-")).read_text())["records"]
        if not results:
            continue
        rows = load_match(p)["decisions"]
        for r in results:
            s=rows[r["tick"]]["state"]
            records.append(dict(r,ball_x=s["ball"][0],width=abs(s["ball"][1])*83.6))
    return records


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    split = groups()
    rules = ("ahead","under_pressure","own_half","outside_final_third","central_midfield","ahead_under_pressure")
    save(OUT/"selective-design.json",dict(rules=rules,method="When a blanket wall pass costs goals, consider "
         "the ball's zone, whether the passer is already ahead, and how closely the carrier is marked. Select "
         "a single mode and football condition with at least 25 windows and better goals for or against at "
         "no cost to the other total, plus more successful returns. Check on at least 12 reserved openings "
         "with the same criteria before full matches. Outside the condition the original player stays in control."))
    if "--design-only" in sys.argv:
        return
    assert (OUT/"train.json").is_file()
    rows = positions(split["train"],"train")
    candidates = [dict(rule=rule,mode=m,score=assess(rows,m,rule)) for m in ("aim_then_kick","kick_then_aim") for rule in rules]
    save(OUT/"selective-training.json",candidates)
    winners = [c for c in candidates if qualifies(c["score"],25)]
    if not winners:
        save(OUT/"selective-decision.json",dict(stopped="training"))
        return
    c = max(winners,key=lambda x:(x["score"]["usual_ga"]-x["score"]["ga"],x["score"]["gf"]-x["score"]["usual_gf"],x["score"]["windows"]))
    save(OUT/"selective-choice.json",c)
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        collect(split["test"],"test",cache)
    finally:
        cache.db.close()
    r=assess(positions(split["test"],"test"),c["mode"],c["rule"])
    save(OUT/"selective-decision.json",dict(selected=c,results=r,advance=qualifies(r,12)))
    print("reserved",c["mode"],c["rule"],r,flush=True)


if __name__=="__main__":
    main()
