"""Check whether other plausible recipients expose offside risk the nominal-receiver warning misses."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,sys
from pathlib import Path
import numpy as np
from label_offside_attempts import OUT,SOURCES,BASE
from match_store import load_match,save
from offside_attempt import log_odds
from onside_passing import margin
from moving_offside import projection
from opponent_receiver import probabilities,weights
from passing_targets import held_key
from short_pass_receiver import encode
from compare_dribble_pursuit import ROOT

TARGET=OUT/"other-receivers"
PARAMS=json.loads((ROOT/"runs/tinker-imitation/concession-risk/switch-of-play/receiver-forecast/model.json").read_text())
@lru_cache(maxsize=1)
def model():return weights(PARAMS["path"],PARAMS["sha256"])
def score(rows,i):
    s=rows[i]["state"]
    if not held_key(s):return 0.
    x,mask,_=encode(rows,i)
    p=probabilities(x,mask,model())[:11]
    ratios=[]
    for t in (0,4,8):
        risk=sum(q for j,q in enumerate(p) if q>0 and (projection(s,j,t) if t else margin(s,j))>0)
        ratios.append(float(risk/max(.15,p.sum())))
    return sum(ratios)/len(ratios)
def one(arg):
    p,subset=arg;rows=load_match(p)["decisions"]
    for r in subset:
        assert rows[r["i"]]["reply"]=="p"
        r["extra"]=score(rows,r["i"])
    return subset
def extract(split):
    cfg=json.loads((OUT/"warning-model.json").read_text());record=json.loads((OUT/(split+"-passes.json")).read_text())["rows"]
    pools={}
    for r in record:
        if r["key"]=="p" and log_odds(r["x"],cfg["model"])<cfg["cut"]:
            pools.setdefault((r["level"],r["seed"]),[]).append({k:r[k] for k in ("level","seed","i","offside")})
    args=[]
    for folder,_ in SOURCES[split]:
        for (level,seed),rows in pools.items():
            p=BASE/folder/level/"usual"/f"match-{seed}.json"
            if p.is_file():args.append((p,rows))
    assert len(args)==len(pools)
    with ProcessPoolExecutor(max_workers=3) as pool:data=[r for v in pool.map(one,args) for r in v]
    return data
def summary(rows,cut):
    flagged=[r for r in rows if r["extra"]>=cut]
    return dict(remaining_short_passes=len(rows),remaining_linked_offsides=sum(r["offside"] for r in rows),
                flagged=len(flagged),true=sum(r["offside"] for r in flagged))
def run():
    TARGET.mkdir(exist_ok=True)
    for split in ("train","tune","reserve"):
        path=TARGET/(split+".json")
        if not path.exists():save(path,extract(split))
        rows=json.loads(path.read_text())
        if split=="train":
            candidates=[]
            for cut in (.1,.15,.2,.25,.3,.4,.5,.6,.7,.8):
                v=summary(rows,cut)
                if v["true"]>=4 and v["true"]/max(1,v["flagged"])>=.18:candidates.append((v["true"],cut))
            if not candidates:
                detail=[(c,summary(rows,c)) for c in (.1,.25,.4,.6,.8)]
                save(TARGET/"decision.json",dict(stage="train",passed=False,cutoffs=detail))
                print("training",detail);return
            threshold=max(candidates)[1];save(TARGET/"threshold.json",dict(cut=threshold))
        cut=json.loads((TARGET/"threshold.json").read_text())["cut"]
        metrics=summary(rows,cut);passed=metrics["true"]>=3 and metrics["true"]/max(1,metrics["flagged"])>=.15
        print(split,cut,metrics,passed,flush=True)
        if split!="train":
            save(TARGET/(split+"-check.json"),dict(passed=passed,counts=metrics))
            if not passed:return
if __name__=="__main__":run()
