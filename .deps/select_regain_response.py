"""Select one observable recovery condition and one alternative action, then test unchanged."""
from collections import Counter
from pathlib import Path
import json,sys
from compare_clean_defenses import frozen_json
from match_store import save
from probe_regain_balance import OUT,ARMS,totals

CONDITIONS=("all","within_25m_of_goal","within_12m_of_goal","immediate_pressure","running_at_own_goal","running_upfield_or_square","direct_tackle","loose_ball_recovery")
def included(f,name):
    return {"all":True,"within_25m_of_goal":f["depth"]<=25,"within_12m_of_goal":f["depth"]<=12,
            "immediate_pressure":f["gap"]<=1.25,"running_at_own_goal":f["goalward"],
            "running_upfield_or_square":not f["goalward"],"direct_tackle":f["loose_ticks"]==0,
            "loose_ball_recovery":f["loose_ticks"]>0}[name]

def prepare():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"experiment-design.json",dict(arms=list(ARMS[1:]),conditions=list(CONDITIONS),
        source="The six reviewed own-half losses are for diagnosis only. For selection and validation use the two disjoint sets of 20 medium matches of the lead-aware incumbent. Choose at most six recoveries per game with a deterministic seed/tick hash, at least 13 seconds apart, without consulting the outcome. A recovery is the first explicit own touch after opponent control, with the ball in our half and an opponent within 3 m. Replay all seven first actions with identical native state and the same genuine hosted follow-up policy through 13 s or a goal. Only the initial button in these diagnostic branches is prescribed.",
        selection="Select on development only. Require at least 12 changed first buttons in 6 matches, no extra concessions and no fewer goals or two-second possessions. Require at least one fewer concession, or at least three additional possessions kept for two seconds with at least as many controlled 12 m advances. Rank first by concessions saved, then goals for, advances, secured possessions, and number of examples. Require the same on confirmation. Then test with Inkling choosing every button in complete medium matches."))

def assess(rows,a,cond):
    subset=[r for r in rows if included(r["situation"],cond)]
    sr=totals(subset);old,new=sr["usual"],sr[a]
    diff={k:new[k]-old[k] for k in ("ga","gf","kept_two","advanced","completed","retained")}
    fixtures=len({r["seed"] for r in subset if r["outcomes"][a]["button"]!=r["outcomes"]["usual"]["button"]})
    passed=fixtures>=6 and new["changed"]>=12 and diff["ga"]<=0 and diff["gf"]>=0 and diff["kept_two"]>=0 and (diff["ga"]<0 or (diff["kept_two"]>=3 and diff["advanced"]>=0))
    return dict(positions=len(subset),changed_games=fixtures,actual_changes=new["changed"],usual=old,alternative=new,delta=diff,passed=passed)
def run(stage):
    prepare()
    if stage=="design":return
    rows=[e for p in sorted((OUT/stage).glob("seed-*.json")) for e in json.loads(p.read_text())["records"]]
    assert len(rows)==json.loads((OUT/(stage+".json")).read_text())["positions"]
    if stage=="development":
        scores=[dict(arm=a,condition=c,**assess(rows,a,c)) for c in CONDITIONS for a in ARMS[1:]]
        def rank(v):
            d=v["delta"]
            return (-d["ga"],d["gf"],d["advanced"],d["kept_two"],v["positions"])
        best=max((v for v in scores if v["passed"]),key=rank,default=None)
        result=dict(selected=best,trials=scores)
    else:
        v=json.loads((OUT/"development-selection.json").read_text())["selected"]
        assert v is not None
        z=assess(rows,v["arm"],v["condition"])
        result=dict(selected=dict(arm=v["arm"],condition=v["condition"],**z) if z["passed"] else None,validation=z)
    save(OUT/(stage+"-selection.json"),result)
    print(stage,result["selected"],flush=True)
if __name__=="__main__":run(sys.argv[1])
