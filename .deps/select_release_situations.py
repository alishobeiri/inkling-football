"""Choose where the onside re-aim preserves the attack, then repeat the comparison on separate fixtures."""
import json,sys
from collections import Counter
from check_kick_release_aim import OUT, RULES, fits
from match_store import save

def stats(items):
    a={}
    for m in ("usual","aim"):
        z=Counter(positions=len(items),fixtures=len({(r["event"]["level"],r["event"]["seed"]) for r in items}))
        for row in items:
            v=row["outcomes"][m]
            z.update(offsides=v["first"]=="offside",completed=v["first"] in ("onside teammate","our other touch"),retained=v["ours"],gf=v["gf"],ga=v["ga"])
        a[m]=z
    a["delta"]={k:a["aim"][k]-a["usual"][k] for k in ("offsides","completed","retained","gf","ga")}
    return a
def accepted(result):
    d=result["delta"]
    return (result["aim"]["positions"]>=20 and result["aim"]["fixtures"]>=10 and d["gf"]>=0 and d["ga"]<=0 and
            d["offsides"]<0 and d["completed"]>0 and d["retained"]>=0)
def run(stage):
    plan="Check the four individual release conditions already defined before the replay study. Pick one using only the first cohort. Require at least 20 positions over ten fixtures, fewer whistles, more completed passes and at least as much retained possession, with no worse goals for or against. Choose the most avoided whistles, then extra completions. Freeze before opening condition-specific outcomes of the second cohort. Only a repeated result justifies a narrower full-match evaluation."
    p=OUT/"conditions-design.json"
    if p.exists():assert json.loads(p.read_text())==plan
    else:save(p,plan)
    assert (OUT/(stage+"-paired.json")).exists()
    rows=[r for p in sorted(OUT.glob("release-"+stage+"-*/seed-*.json")) for r in json.loads(p.read_text())["records"]]
    if stage=="test":
        results={k:stats([r for r in rows if fits(r["event"],k)]) for k in RULES if k!="all"}
        candidates=[k for k,t in results.items() if accepted(t)]
        choice=max(candidates,key=lambda k:(-results[k]["delta"]["offsides"],results[k]["delta"]["completed"],results[k]["delta"]["gf"])) if candidates else None
        save(OUT/"conditions-test.json",dict(selected=choice,results=results));print(choice,{k:v["delta"] for k,v in results.items()},flush=True)
    else:
        choice=json.loads((OUT/"conditions-test.json").read_text())["selected"]
        if choice is None:return
        v=stats([r for r in rows if fits(r["event"],choice)])
        save(OUT/"conditions-fresh.json",dict(rule=choice,passed=accepted(v),results=v))
        print(choice,accepted(v),v,flush=True)
if __name__=="__main__":run(sys.argv[1])
