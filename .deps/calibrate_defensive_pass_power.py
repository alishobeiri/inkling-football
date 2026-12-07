"""Measure whether the number of consecutive pass inputs predicts the shirt selected at release."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot

from match_store import load_match,save
from outlet_windup import POWER
from pass_gauge import target as gauge_target
from passing_targets import held_key,receivers,receiver_on_heading
from replay_scoring_regains import LATEST
from replay_windup_aim import OUT as PROJECT
from tactical_context import xy
from test_archived_tactics_together import OUT as LEAGUE

OUT=PROJECT/"kick-duration"


def target(case,offset,scale):
    return gauge_target(case["pitch"],case["key"],case["aim"],case["ticks"],offset,scale)[0]


def sample(path,opposing=False):
    game=load_match(path)
    rows=game["decisions"]
    records=[]
    skip=-1
    for i,r in enumerate(rows[:-24]):
        if i<=skip or r["reply"] not in POWER:
            continue
        s=r["state"]
        n=s["active"]
        aim=held_key(s)
        if not n or not aim or s["mode"]!="normal" or s["possession"]!=[0,n] or (s["ball"][0]>=0)!=opposing:
            continue
        for prev in reversed(rows[max(0,i-8):i]):
            if prev["state"]["possession"]!=[0,n] or prev["state"]["mode"]!="normal":
                break
            if prev["reply"] in ("p","h","l","s"):
                break
        else:
            prev=None
        if prev and prev["state"]["possession"]==[0,n] and prev["state"]["mode"]=="normal" and prev["reply"] in ("p","h","l","s"):
            continue
        key=r["reply"]
        ticks=0
        for j in range(i,i+20):
            a,b=rows[j]["state"],rows[j+1]["state"]
            skip=j
            if (a["mode"]!="normal" or b["mode"]!="normal" or b["score"]!=s["score"]
                    or a["active"]!=n or a["possession"][0]==1 or b["possession"][0]==1):
                break
            button=rows[j]["reply"]
            if button in ("p","h","l","s") and button!=key:
                break
            if ticks==j-i and button==key:
                ticks+=1
            before,after=xy(a["ball_direction"]),xy(b["ball_direction"])
            changed=hypot(*after)*544>7 and dist(before,after)*544>5
            if changed and dist(xy(a["ours"][n]),xy(a["ball"]))*54.4<2.5:
                if b["active"]==n:
                    continue
                pitch=receivers(s,rows[i-1]["state"] if i else None)
                selected=b["active"]
                if not any(q[0]==selected for q in pitch[2]):
                    break
                records.append(dict(seed=game["seed"],tick=i,key=key,ticks=ticks,aim=aim,pitch=pitch,selected=selected,
                                    stable=all(held_key(row["state"])==aim for row in rows[i:j+1]),
                                    old=receiver_on_heading(*pitch,aim,POWER[key])[0],release=j-i))
                break
            if b["active"]!=n:
                break
    return records


def report(rows,params):
    groups={}
    for label,group in (("all",rows),("stable",[r for r in rows if r["stable"]]),
                        ("stable_and_repeated",[r for r in rows if r["stable"] and r["ticks"]>=2])):
        c=Counter()
        for r in group:
            old=r["old"]
            n=target(r,*params)
            c.update(attempts=1,old_correct=old==r["selected"],duration_correct=n==r["selected"],
                     disagreement=old!=n,corrected=old!=n and n==r["selected"],broken=old!=n and old==r["selected"])
        groups[label]=c
    return groups


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=dict(train=sorted(LATEST.glob("match-*.json"))+sorted((LEAGUE/"development/offside").glob("match-*.json")),
              test=sorted((LEAGUE/"confirmation/offside").glob("match-*.json")))
    assert len({p.stem for v in sets.values() for p in v})==84
    save(OUT/"design.json",dict(matches={k:[p.stem for p in v] for k,v in sets.items()},method=
         "When the ball accelerates near the initial outfielder and control switches directly to a teammate "
         "in the same simulator tick, use the newly selected shirt as an observable approximation to the "
         "engine's target. Compare the current fixed pass distances to the native human controller power "
         "formula using the observed number of consecutive input ticks. Fit a common timing offset and "
         "distance scale on 44 games. Hold out 40 others. Do not treat a selected shirt as a completed pass. "
         "Measure both all cases and cases where the input direction never changed before release."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups={k:[r for batch in pool.map(sample,v) for r in batch] for k,v in sets.items()}
    stable=[r for r in groups["train"] if r["stable"]]
    grid=[(d,m) for d in (0,-.5,.5,1,2) for m in (1,.8,1.2)]
    selected=max(grid,key=lambda p:sum(target(r,*p)==r["selected"] for r in stable))
    result={k:report(v,selected) for k,v in groups.items()}
    counts=result["test"]["stable"]
    passed=counts["attempts"]>=100 and counts["duration_correct"]>=counts["old_correct"]+.04*counts["attempts"]
    save(OUT/"results.json",dict(params=selected,groups=result,passed=passed))
    print(selected,result,passed,flush=True)
