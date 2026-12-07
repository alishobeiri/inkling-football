"""Fit first-button forecasts and independently measure when a completion breaks down."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist

import numpy as np
from compare_clean_defenses import frozen_json
from forecast_native_shots import fit, scores
from match_store import load_match, save
from pass_retention import geometry
from shot_preparation import metres
from trace_native_concessions import OUT as LOGS, source

OUT=LOGS/"keeping-possession-after-passing"
GROUPS=("training_early","training_later","development","confirmation","official","test_new")


def classify(rows, touches, i):
    initial=rows[i]["state"];sender=initial["active"];score=initial["score"]
    receiver=None;arrived=None;space=None;requested_target=None
    for j in range(i,min(i+51,len(rows))):
        s=rows[j]["state"]
        if j>i and (s["mode"]!="normal" or s["score"]!=score):
            return ("shot" if s["score"][0]>score[0] else "stoppage"),receiver,arrived,space,requested_target
        team,shirt=s["possession"]
        if team==1:return "lost",receiver,arrived,space,requested_target
        if receiver is None and team==0 and shirt!=sender:
            receiver,arrived=shirt,j
            space=min(dist(metres(s["ours"][shirt]),metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        for e in touches.get(j,()):
            if e["team"]==0 and e["type"]=="kicked":
                if receiver is not None and e["action"]=="shot":return "shot",receiver,arrived,space,requested_target
                if receiver is None and e["shirt"]==sender and "targets" in e and requested_target is None:
                    requested_target=e["targets"][-1]
        if arrived is not None and j-arrived>=10:
            return "retained",receiver,arrived,space,requested_target
    return "unresolved",receiver,arrived,space,requested_target


def read_match(job):
    stage,path=job
    game=load_match(path);rows=game["decisions"]
    log=json.loads((LOGS/stage/path.name).read_text());touches=defaultdict(list)
    for e in log["touches"]:touches[e["tick"]].append(e)
    out=[]
    for i,r in enumerate(rows[:-51]):
        button=r["reply"]
        if button not in ("h","l","p"):continue
        f=geometry(rows,i,button)
        if not f:continue
        result,receiver,arrived,space,selected=classify(rows,touches,i)
        out.append(dict(seed=game["seed"],tick=i,button=button,result=result,receiver=receiver,
                        arrived=arrived,gap=space,native_target=selected,**f))
    return out


def summarize(records):
    def counts(rs):
        return dict(attempts=len(rs),received=sum(r["receiver"] is not None for r in rs),
                    kept=sum(r["result"] in ("retained","shot") for r in rs),
                    immediately_lost=sum(r["result"]=="lost" and r["receiver"] is not None for r in rs),
                    outcomes=dict(Counter(r["result"] for r in rs)))
    return {k:counts([r for r in records if pred(r)]) for k,pred in {
        "all":lambda r:True,"short":lambda r:r["button"]=="p","lob":lambda r:r["button"]=="h",
        "long":lambda r:r["button"]=="l","marked_at_receipt":lambda r:r["gap"] is not None and r["gap"]<4,
        "space_at_receipt":lambda r:r["gap"] is not None and r["gap"]>=4}.items()}


def arrays(records):
    return np.array([r["vector"] for r in records]),np.array([r["result"] not in ("retained","shot") for r in records],float)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Include each new normal-play, own-half pass request by the controlled outfielder with a direction held and at least 51 remaining ticks. Exclude repeat requests during windup. Count success when a different teammate controls the ball before any rival possession or stoppage and for the next second the team avoids opponent possession or stoppage, or shoots sooner. An unresolved transition by 5 s counts as unsuccessful. Estimate risk at the original button using only current geometry and recent observed control. Fit on 40 games, set a top-quartile warning threshold on another 20, and independently test discrimination on three untouched seed groups of 20. At receipt separately count turnovers within one second for teammates with under 4 m to a marker versus more room."))
    by={}
    for stage in GROUPS:
        dst=OUT/(stage+".json")
        if not dst.exists():
            paths=sorted(source(stage).glob("match-*.json"))
            with ProcessPoolExecutor(max_workers=3) as pool:
                out=[r for rs in pool.map(read_match,[(stage,p) for p in paths]) for r in rs]
            save(dst,out)
        by[stage]=json.loads(dst.read_text())
    assert sum(len({r["seed"] for r in v}) for v in by.values())==len({r["seed"] for rs in by.values() for r in rs})==120
    model=fit(*arrays(by[GROUPS[0]]+by[GROUPS[1]]))
    tune,_=arrays(by["development"]);cut=float(np.quantile(scores(tune,model),.75))
    threshold=float(1/(1+np.exp(-cut)))
    test={}
    for stage in GROUPS[3:]:
        x,y=arrays(by[stage]);high=scores(x,model)>=cut
        test[stage]=dict(flagged=int(high.sum()),flagged_failed=int(y[high].sum()),
                       others=int((~high).sum()),others_failed=int(y[~high].sum()))
    passed=all(r["flagged"]>=30 and r["flagged_failed"]/r["flagged"]-r["others_failed"]/r["others"]>=.12 for r in test.values())
    report=dict(test=test,threshold=threshold,passed=passed,model=model,
                summary=summarize([r for rs in by.values() for r in rs]))
    save(OUT/"report.json",report);print(passed,threshold,test,report["summary"],flush=True)


if __name__=="__main__":main()
