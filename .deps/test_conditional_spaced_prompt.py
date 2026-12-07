"""Learn whether to enable the extra defensive prompt from paired terminal football rewards."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from audit_pre_receipt_motion import groups, OUT as RECEIPTS
from compare_clean_defenses import frozen_json
from crowded_regain import read as race
from lead_reception import dot,unit
from match_store import load_match,save
from match_analysis import score_totals
from play_crowded_warning import read

OUT=RECEIPTS.parent/"conditional-defensive-prompt"
# Modest family fixed before inspecting paired rewards. Only switch away from the serving policy.
CUTS={"lead":[0],"minutes":[15,30,45],"depth":[20,32],"width":[12,22],
      "rival_holds":[0],"sprint":[0],"shield_side":[0],"gap":[1.5,3.0],"rival_gap":[1.5,3.0]}
def one(p):
    name={"warning":"current","selected":"prior","spaced":"prior"}[p.parent.name]
    base=p.parent.parent/name/p.name
    if not base.exists() and p.parent.parent.name.startswith("screen-"):
        from play_compared_runs import OUT as EARLIER
        base=EARLIER/p.parent.parent.name/name/p.name
    a=load_match(base);b=load_match(p);assert a["seed"]==b["seed"]
    for i,(old,new) in enumerate(zip(a["decisions"],b["decisions"],strict=True)):
        assert old["state"]==new["state"]
        if tag:=new.get("crowded_warning"):
            assert old["reply"]==tag["original"]
            s=old["state"];f=race(s)
            shoulder=unit(f["enemy"][0]-f["ball"][0],f["enemy"][1]-f["ball"][1])
            return dict(seed=b["seed"],tick=i,prior=a["score"],selected=b["score"],
                x=dict(lead=s["score"][0],minutes=i*.03,depth=f["depth"],width=abs(f["ball"][1]),
                       rival_holds=int(f["side"]==1),sprint=int(f["sprint"]),
                       shield_side=dot((f["body"][0]-f["ball"][0],f["body"][1]-f["ball"][1]),shoulder),
                       gap=f["gap"],rival_gap=dist(f["enemy"],f["ball"])))
        assert old["reply"]==new["reply"]
    assert a["score"]==b["score"]
    return dict(seed=b["seed"],tick=None,prior=a["score"],selected=b["score"],x=None)

def use_prior(r,rule):
    if not r["x"]:return False
    key,cut,low=rule
    return (r["x"][key]<=cut)==low
def score(rows,which):
    return score_totals([r[which] if isinstance(which,str) else r["prior" if use_prior(r,which) else "selected"] for r in rows])
def value(r):
    return r["goals_for"]-1.5*r["goals_against"]+r["wins"]+2*r["clean_wins"]
def passed(r,b):
    return (r["wins"]>=b["wins"] and r["clean_wins"]>=b["clean_wins"] and r["goals_against"]<=b["goals_against"] and
            r["goals_for"]-r["goals_against"]>=b["goals_for"]-b["goals_against"] and
            (r["clean_wins"]>b["clean_wins"] or r["goals_against"]<b["goals_against"]))
def main():
    OUT.mkdir(exist_ok=True)
    gs=groups()
    frozen_json(OUT/"design.json",dict(cuts=CUTS,groups={k:[p.name for p in ps] for k,ps in gs.items()},
        method="Choose one threshold at the first eligible prompt from screen plus first (80). Use true paired terminal outcomes; common prefix checked. Maximize goals for minus 1.5 times against, plus wins and twice clean wins, requiring wins, clean wins, concessions and goal difference to pass against always-spaced. Require at least 15 prescriptions of each strategy. Freeze before separate 40 and random 60. Require both held groups to pass against both fixed policies for live replication."))
    for k,ps in gs.items():
        d=OUT/(k+".json")
        if not d.exists():
            with ProcessPoolExecutor(3) as pool:save(d,list(pool.map(one,ps)))
    train=read(OUT/"screen.json")+read(OUT/"first.json");candidates=[]
    for feature,cuts in CUTS.items():
        for cut in cuts:
            for low in (False,True):
                rule=[feature,cut,low];n=sum(use_prior(r,rule) for r in train);n_any=sum(r["x"] is not None for r in train)
                result=score(train,rule)
                if 15<=n<=n_any-15 and passed(result,score(train,"selected")):candidates.append((value(result),rule))
    best=max(candidates,key=lambda a:a[0])[1] if candidates else None
    frozen_json(OUT/"selection.json",dict(choose_prior_if=best))
    groups2={"training":train,"second":read(OUT/"second.json"),"random":read(OUT/"random.json")}
    report={}
    for k,rs in groups2.items():
        fixed={p:score(rs,p) for p in ("selected","prior")}
        chosen=score(rs,best) if best else fixed["selected"]
        report[k]=dict(fixed=fixed,conditional=chosen,opportunities=sum(r["x"] is not None for r in rs),
                       switches=sum(use_prior(r,best) for r in rs) if best else 0,passed=all(passed(chosen,b) for b in fixed.values()))
    save(OUT/"report.json",dict(rule=best,groups=report));print(best,report,flush=True)
if __name__=="__main__":main()
