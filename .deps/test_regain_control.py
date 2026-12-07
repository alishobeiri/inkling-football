"""Fit, externally validate, then test a warning for a touch that is likely to spill back to the opponent."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import json

import numpy as np
from audit_contested_regains import regains
from audit_new_qualifications import audit
from audit_own_half_losses import examine
from exposed_recovery import first_touch
from match_analysis import score_totals
from match_store import load_match,save
from regain_control import measurements,messages,probability
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import OUT as LEAGUE,acceptable
from test_central_regain import BASE
from test_exposed_recovery import OUT as PROJECT
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=PROJECT/"fleeting-control"
SYSTEM=("You defend left. The game has briefly credited you with the ball, but it may already be slipping "
        "away under the challenge. Read the projected loose ball and keep your body between it and goal. "
        "Use a kick if you can actually reach and direct it. Choose one displayed button."+MENU_SUFFIX)


def spill(rows,i):
    first=rows[i]["state"]
    n=first["active"]
    continuous=1
    for row in rows[i+1:i+13]:
        s=row["state"]
        if s["score"]!=first["score"]:
            return int(s["score"][1]>first["score"][1])
        if s["mode"]!="normal":
            return None
        side,owner=s["possession"]
        if side==1:
            return 1
        if side==0 and owner!=n:
            return 0
        continuous=continuous+1 if side==0 else 0
        if continuous>=3:
            return 0
    return None


def examples(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    samples=[]
    for e in regains(g):
        i=e["tick"]
        if i+12>=len(rows) or e["nearest"]>3 or rows[i]["state"]["ball"][0]>=0:
            continue
        y=spill(rows,i)
        if y is None:
            continue
        x,_=measurements(rows,i)
        samples.append((x,y,first_touch(rows,i) is not None,g["seed"]))
    return samples


def fit(rows):
    x=np.asarray([r[0] for r in rows])
    y=np.asarray([r[1] for r in rows])
    mean=x.mean(axis=0)
    scale=np.maximum(.07,x.std(axis=0))
    data=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-4,4)))
    w=np.zeros(data.shape[1])
    penalty=np.diag([0]+[8]*len(mean))
    for _ in range(16):
        p=1/(1+np.exp(-(data@w).clip(-30,30)))
        step=np.linalg.solve((data.T*(p*(1-p)))@data+penalty,data.T@(y-p)-penalty@w)
        w+=step
        if max(abs(step))<1e-6:
            break
    return dict(mean=mean.tolist(),scale=scale.tolist(),bias=float(w[0]),weights=w[1:].tolist())


def scores(rows,m,prior):
    p=np.array([probability(r[0],m) for r in rows])
    y=np.array([r[1] for r in rows])
    delta=p[y==1,None]-p[y==0]
    flags=p>=.55
    return dict(touches=len(y),spills=int(y.sum()),auc=float((delta>0).mean()+.5*(delta==0).mean()),
                brier=float(np.mean((y-p)**2)),prior_brier=float(np.mean((y-prior)**2)),
                warnings=int(flags.sum()),spills_when_warned=int(y[flags].sum()))


def play(stage,mode,seeds,cfg):
    fs=json.loads((LATEST/"features.json").read_text())
    candidate=dict(fs,regain_control=cfg)
    stats=Counter()
    outcomes=[]
    for g in fixtures(OUT/stage/mode,candidate if mode=="warn" else fs,seeds):
        outcomes.append(g["score"])
        lost,_=examine(g)
        stats.update(own_half_losses=len(lost),goals_after_loss=sum(e["goal"] for e in lost))
        rows=g["decisions"]+[dict(state=g["final_state"])]
        probe=dict(g,features=candidate)
        for i,r in enumerate(rows[:-12]):
            cue=messages(probe,i)
            if cue:
                stats.update(warnings=1,spill=spill(rows,i)==1,kick=r["reply"] in ("l","h","p","s"))
    return dict(**score_totals(outcomes),first_touches=stats)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    train=sorted(BASE.glob("match-*.json"))+sorted(LATEST.glob("match-*.json"))+sorted((LEAGUE/"development/offside").glob("match-*.json"))
    test=sorted((LEAGUE/"confirmation/offside").glob("match-*.json"))
    assert len(train)==84 and len(test)==40 and len({p.stem for p in train+test})==124
    stages=dict(development=list(range(14415,14435)),confirmation=list(range(14435,14475)))
    save(OUT/"design.json",dict(train=[p.stem for p in train],test=[p.stem for p in test],seeds=stages,system=SYSTEM,
         method="Use only current and prior observations at a pressured recovery. Predict whether the opponent "
         "will regain before a teammate controls or the first carrier keeps three consecutive ticks, within "
         "1.2 seconds. Exclude unresolved ball flights and stoppages from classifier labels. Test on other seeds. "
         "Only warn the live low-cover player when its held-out subgroup has AUC >=0.70, improved Brier score, "
         "at least 15 alerts at threshold 0.55 and a majority of those alerts actually spilled. Measure real "
         "goals, clean wins and own-half scoring losses."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=[e for game in pool.map(examples,train) for e in game]
        reserved=[e for game in pool.map(examples,test) for e in game]
    model=fit(data)
    low=[r for r in reserved if r[2]]
    q=scores(low,model,np.mean([r[1] for r in data if r[2]]))
    overall=scores(reserved,model,np.mean([r[1] for r in data]))
    passed=(q["auc"]>=.70 and q["brier"]<q["prior_brier"] and q["warnings"]>=15 and
            q["spills_when_warned"]>.5*q["warnings"])
    cfg=dict(system=SYSTEM,estimate=model,threshold=.55)
    save(OUT/"calibration.json",dict(train=len(data),exposed=q,all=overall,config=cfg,passed=passed))
    print("calibration",q,overall,passed,flush=True)
    if not passed:
        save(OUT/"decision.json",dict(stopped="unseen touch prediction"))
    else:
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,cfg) for m in ("regular","warn")}
                a,b=jobs["warn"].result(),jobs["regular"].result()
            passed=(a["first_touches"]["warnings"]>0 and acceptable(a,b) and
                    a["first_touches"]["goals_after_loss"]<=b["first_touches"]["goals_after_loss"])
            save(OUT/(stage+".json"),dict(warn=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/warn","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
