"""Choose whether to use scoreless pressing advice from the first approach and its full-match return."""
from concurrent.futures import ProcessPoolExecutor
import json

from compare_clean_defenses import frozen_json
from lead_reception import dot, read, unit
from match_analysis import score_totals
from match_store import load_match, save
from short_pass_projection import UNIT
from test_contact_refresh import OUT as PRIOR, LEDGER
from test_carrier_only_contact import OUT as CARRIER

OUT=LEDGER/"crowded-regain-warning/opening-tactics"
CUTS={"depth":[18,30],"is_goal_side":[0],"moving_to_ball":[0,.6],"run_to_ball":[0,.6],
      "space":[1,2],"sprinting":[.5],"wide":[12,22],"minutes":[10,25]}


def context(s,f):
    body=(f["me"][0]-f["ball"][0],f["me"][1]-f["ball"][1])
    goal=unit(-54.4-f["ball"][0],-f["ball"][1])
    return dict(depth=f["depth"],is_goal_side=dot(body,goal),moving_to_ball=dot(f["velocity"],f["to_ball"]),
                run_to_ball=dot(UNIT.get(f["head"],(0,0)),f["to_ball"]),space=f["pressure"],
                sprinting=float(f["sprint"]),wide=f["width"],minutes=(3000-s["steps_left"])*.03)


def one(job):
    base,alt=job;a=load_match(base);b=load_match(alt)
    for r,z in zip(a["decisions"],b["decisions"],strict=True):
        assert r["state"]==z["state"]
        if z["state"]["score"]==[0,0] and (tag:=z.get("lead_contact")):
            assert not r.get("lead_contact") and tag["original"]==r["reply"]
            f=read(z["state"],include_scoreless=True)
            return dict(seed=a["seed"],tick=z["frame"],x=context(z["state"],f),current=a["score"],coached=b["score"])
        assert r["reply"]==z["reply"]
    assert a["score"]==b["score"]
    return dict(seed=a["seed"],tick=None,x=None,current=a["score"],coached=b["score"])


def used(rule,row):
    if row["x"] is None:return False
    if rule is None:return False
    if rule=="all":return True
    key,cut,side=rule
    return (row["x"][key]<=cut)==(side=="low")


def totals(rows,rule):
    chosen=[used(rule,r) for r in rows]
    return dict(**score_totals([r["coached" if use else "current"] for r,use in zip(rows,chosen,strict=True)]),
                opted_in=sum(chosen),score_changed=sum(use and r["current"]!=r["coached"] for r,use in zip(rows,chosen,strict=True)))


def better(a,b):
    return (b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and b["goals_against"]<=a["goals_against"] and
            b["goals_for"]>=.95*a["goals_for"] and (b["wins"]>a["wins"] or b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"]))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(cuts=CUTS,
        method="Compare complete archived verified paired hard trajectories with and without extra coaching at 0-0. The first possible instruction occurs at precisely the same state and time. At that moment, choose once whether to use that coaching for the rest of 0-0. Features come only from the observation. Fit each of two coaching options on its earlier 40. Pick one family and one rule using training results alone. Evaluate on that family's later 40. A passing retrospective result requires an independent prospective full-match test.",
        return_rule="Match return is goals scored minus conceded, plus one-half per clean win and one-quarter per win. Require the same scoring and clean-result gates as the live trial. A conditional option must activate in at least eight training matches."))
    seq={}
    for name,root in (("level_score",PRIOR),("carrier_only",CARRIER)):
        seq[name]={}
        for phase in ("screen","repeat"):
            dest=OUT/f"{name}-{phase}.json"
            if not dest.exists():
                jobs=[]
                for part in ("a","b"):
                    folder=root/(phase+"-"+part)
                    a=folder/"current";b=folder/name
                    for d in (a,b):
                        verified=json.loads((d/"verified-decisions.json").read_text())
                        assert len(verified)==20 and all(r["verified_decisions"]==3001 for r in verified)
                    jobs.extend((p,b/p.name) for p in sorted(a.glob("match-*.json")))
                with ProcessPoolExecutor(3) as pool:rows=list(pool.map(one,jobs))
                save(dest,rows)
            seq[name][phase]=json.loads(dest.read_text())
    candidates=[]
    for name,splits in seq.items():
        train=splits["screen"];base=totals(train,None)
        for rule in ([k,c,d] for k,cs in CUTS.items() for c in cs for d in ("low","high")):
            score=totals(train,rule)
            if score["opted_in"]<8 or score["score_changed"]<4 or not better(base,score):continue
            def value(x):return x["goals_for"]-x["goals_against"]+.5*x["clean_wins"]+.25*x["wins"]
            candidates.append(((value(score)-value(base),score["clean_wins"]-base["clean_wins"]),name,rule))
    best=max(candidates,key=lambda item:item[0]) if candidates else None
    selection=dict(option=best[1],rule=best[2]) if best else None
    frozen_json(OUT/"selection.json",dict(selected=selection))
    result={}
    if best:
        for g,rs in seq[best[1]].items():
            a,b=totals(rs,None),totals(rs,best[2])
            result[g]=dict(current=a,always=totals(rs,"all"),chosen=b,passed=better(a,b))
    save(OUT/"report.json",dict(selected=selection,groups=result))
    print(selection,json.dumps(result),flush=True)


if __name__=="__main__":main()
