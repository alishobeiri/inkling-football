"""Measure risk on all home-half turnovers and check example forecasts against unseen reference games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from audit_pre_receipt_motion import groups
from learn_hard_defensive_examples import OUT
from match_store import load_match,save
from play_crowded_warning import read
from recovery_examples import UNIT,offer,transition
from tactical_context import direction


def measure(path):
    g=load_match(path)
    cfg=read(OUT/"model.json")
    rows=g["decisions"]+[dict(state=g["final_state"])]
    c=Counter()
    for i,r in enumerate(rows[:-200]):
        s=r["state"]
        if transition(rows,i)!=i:
            continue
        tag=offer(rows,i,r["reply"],cfg)
        regain=None
        ga=0
        for j in range(i+1,i+201):
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":
                ga=z["score"][1]>s["score"][1]
                break
            if z["possession"][0]==0:
                regain=j
                break
        immediate_loss=False
        if regain is not None:
            for j in range(regain+1,min(len(rows),regain+21)):
                z=rows[j]["state"]
                if z["mode"]!="normal" or z["score"]!=s["score"] or z["ball"][0]>=0:
                    break
                if z["possession"][0]==1:
                    immediate_loss=True
                    break
        for name in ("all","offered" if tag else "uncovered"):
            for key,num in dict(n=1,regained=int(regain is not None),regained_3s=int(regain is not None and regain-i<=30),
                                lost_again_2s=immediate_loss,goal_before_regain=ga,
                                ga_20s=rows[i+200]["state"]["score"][1]-s["score"][1]).items():
                c[name+"_"+key]+=num
    return c


def reference():
    records=json.loads(read(OUT/"model.json")["examples"])
    c=Counter()
    for r in records:
        if r["tick"]!=int(r["spell"].split("/")[1]):
            continue
        x=np.array(r["x"]);ns=sorted((float(np.sum((np.array(q["x"])-x)**2)),j)
                for j,q in enumerate(records) if q["seed"]!=r["seed"])
        seen=set();neighbors=[]
        for _,j in ns:
            q=records[j]
            if q["spell"] in seen:continue
            seen.add(q["spell"]);neighbors.append(q)
            if len(neighbors)==9:break
        primary,n=Counter(q["key"] for q in neighbors).most_common(1)[0]
        aligned=[q for q in neighbors if np.dot(UNIT[q["key"]],UNIT[primary])>.65]
        c["onsets"]+=1
        if n<4 or len(aligned)<6:continue
        relative=x[:2]*3
        motion=x[2:4]*.32
        carrier=x[4:6]*.32
        intercept=direction(carrier*4,relative+motion)
        goal=direction((-2.,0.),relative+motion)
        c["covered"]+=1
        for name,k in (("examples",primary),("intercept",intercept),("goal_side",goal)):
            c[name+"_exact"]+=k==r["key"]
            c[name+"_within_45"]+=int(k in UNIT and np.dot(UNIT[k],UNIT[r["key"]])>.65)
    return c


def main():
    g=groups()
    paths=g["screen"]+g["first"]+g["second"]+g["random"]
    assert len(paths)==len({p.name for p in paths})==180
    with ProcessPoolExecutor(4) as pool:
        c=sum(pool.map(measure,paths),Counter())
    report=dict(matches=len(paths),incumbent_turnovers=c,reference_held_out_by_match=reference())
    save(OUT/"coverage.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
