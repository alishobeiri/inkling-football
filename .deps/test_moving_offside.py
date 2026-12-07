"""Validate the offside line at observed ball release, then offer the forecast in full matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import json
from math import dist,hypot

import numpy as np
from audit_new_qualifications import audit
from audit_offside_passes import sample as pass_outcomes
from audit_own_half_losses import examine
from branch_runner_or_carrier import ROOT
from match_analysis import score_totals
from match_store import load_match,save
from moving_offside import briefing,pass_read,projection
from onside_passing import POWER,margin
from player_context import messages_at
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from tactical_context import xy
from test_archived_tactics_together import OUT as LEAGUE,acceptable
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=ROOT/"runs/tinker-imitation/concession-risk/onside-passing/at-release"
SYSTEM=("We attack right. Choose between carrying and passing. The receiver must be onside when the "
        "ball actually leaves the player's foot. If the run will cross the line during the wind-up, "
        "you can keep the ball and look again. Use one displayed button."+MENU_SUFFIX)


def attempts(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    samples=[]
    last=-1
    for i,row in enumerate(rows[:-14]):
        if i<=last or row["reply"] not in POWER:
            continue
        s=row["state"]
        read=pass_read(rows,i,row["reply"])
        if read is None:
            continue
        n,now,_=read
        if abs(now)>8:
            continue
        carrier=s["active"]
        for j in range(i,i+12):
            a,b=rows[j]["state"],rows[j+1]["state"]
            if a["mode"]!="normal" or b["mode"]!="normal" or a["score"]!=s["score"] or b["score"]!=s["score"]:
                break
            if a["possession"]!=[0,carrier]:
                break
            va,vb=xy(a["ball_direction"]),xy(b["ball_direction"])
            if (hypot(*vb)*544>7 and dist(va,vb)*544>5 and
                    dist(xy(a["ours"][carrier]),xy(a["ball"]))*54.4<2.5):
                if b["possession"][0]==1:
                    break
                samples.append(dict(seed=g["seed"],tick=i,key=row["reply"],release=j-i,now=now,
                                    observed=margin(a,n),projected=[projection(s,n,t) for t in range(11)]))
                break
        last=j
    return samples


def metrics(rows,ticks):
    now=np.array([r["now"] for r in rows])
    predicted=np.array([r["projected"][ticks[r["key"]]] for r in rows])
    truth=np.array([r["observed"] for r in rows])
    also=(now>=-5)&(now<=0)
    warn=also&(predicted>=.6)
    return dict(attempts=len(rows),stationary_mae=float(abs(now-truth).mean()),projected_mae=float(abs(predicted-truth).mean()),
                near_onside=int(also.sum()),crossed=int((also&(truth>0)).sum()),warnings=int(warn.sum()),
                crossed_when_warned=int((warn&(truth>0)).sum()))


def play(stage,mode,seeds,cfg,dest=OUT):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode=="forecast":
        fs["moving_offside"]=cfg
    scores=[]
    c=Counter()
    for g in fixtures(dest/stage/mode,fs,seeds):
        scores.append(g["score"])
        lost,_=examine(g)
        c.update(own_half_losses=len(lost),goals_after_loss=sum(e["goal"] for e in lost))
        for r in pass_outcomes(dest/stage/mode/f"match-{g['seed']}.json"):
            c.update(passes=1,their_free_kick=r["outcome"]=="their free kick")
        if mode=="forecast":
            for i,row in enumerate(g["decisions"]):
                if messages_at(g,i)[0]["content"]!=cfg["system"]:
                    continue
                _,info=briefing(g,i)
                c.update(shown=1,carried=row["reply"]==info["carry"],passed=row["reply"]==info["pass_key"])
    return dict(**score_totals(scores),passing=c)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    dev=sorted((LEAGUE/"development/offside").glob("match-*.json"))+sorted(LATEST.glob("match-*.json"))
    test=sorted((LEAGUE/"confirmation/offside").glob("match-*.json"))
    assert len(dev)==44 and len(test)==40 and len({p.stem for p in dev+test})==84
    seeds=dict(development=list(range(14475,14495)),confirmation=list(range(14495,14535)))
    save(OUT/"design.json",dict(seeds=seeds,train=[p.stem for p in dev],test=[p.stem for p in test],
         method="Fit separate lookahead times for short, long and high pass by geometric error at the last "
         "observed tick before the ball accelerates near the passer. Validate projected runner margin versus "
         "the instantaneous margin on forty separate seeds. This is geometry of an estimated receiver, not "
         "a referee decision. Require lower mean absolute error, ten alerts and a majority truly past the line "
         "at release. Keep the current offside cue. Only add a warning for a runner still onside whose projected "
         "margin exceeds 0.6 m. Compare actual full matches, tracking opponent free kicks as a proxy."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        a=[r for g in pool.map(attempts,dev) for r in g]
        b=[r for g in pool.map(attempts,test) for r in g]
    ticks={k:min(range(11),key=lambda t:sum(abs(r["projected"][t]-r["observed"]) for r in a if r["key"]==k)) for k in POWER}
    cfg=dict(system=SYSTEM,ticks=ticks,threshold=.6)
    m=metrics(b,ticks)
    passed=m["projected_mae"]<m["stationary_mae"] and m["warnings"]>=10 and m["crossed_when_warned"]>.5*m["warnings"]
    save(OUT/"release-calibration.json",dict(config=cfg,train=metrics(a,ticks),test=m,passed=passed))
    print("geometry",ticks,m,passed,flush=True)
    if not passed:
        save(OUT/"decision.json",dict(stopped="unseen release prediction"))
    else:
        for stage,ss in seeds.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,ss,cfg) for m in ("regular","forecast")}
                new,base=jobs["forecast"].result(),jobs["regular"].result()
            passed=(new["passing"]["carried"]>0 and acceptable(new,base) and
                    new["passing"]["goals_after_loss"]<=base["passing"]["goals_after_loss"])
            save(OUT/(stage+".json"),dict(forecast=new,regular=base,passed=passed))
            print(stage,new,base,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/forecast","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
