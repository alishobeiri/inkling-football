"""Replay possession decisions with warnings derived from observed engine pass targets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sys
import numpy as np
from branch_return_run import collect
from calibrate_native_pass_targets import OUT as CALIBRATION, dist, fixtures, geometry, sample
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from moving_offside import projection
from offside_attempt import initial_request
from offside_guard import onside_outlet
from onside_passing import POWER,margin
from passing_targets import held_key,receivers
from player_context import KEY_TO_ACTION
from probe_moving_short_target import engine
from protected_pass import turn
from sampling_protocol import MENU_SUFFIX

OUT=CALIBRATION/"possession-warning"
SYSTEM=("You control @. We attack right. Before pressing pass, check who is likely to get the ball. "
        "If a runner will be offside when your foot plays the ball, find a legal teammate or carry "
        "into space. Play the original pass when the runner can receive legally. Choose one displayed button."+MENU_SUFFIX)

@lru_cache(maxsize=1)
def weights():
    with np.load(CALIBRATION/"target-estimator.npz",allow_pickle=False) as a:return dict(a)

def predict(x,mask):
    w=weights()
    return dist(np.clip((x-w["mean"])/w["scale"],-7,7),mask,w["w"])

def risk(p,margins):return p/(1+np.exp(-np.clip(margins,-20,20)))

def folder(stage):return PARENT/"contested-regain-decisions/full-matches"/stage/"medium/usual"

def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/"design.json").exists():return
    assert json.loads((CALIBRATION/"result.json").read_text())["passed"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tune=[e for game in pool.map(sample,list(fixtures())[20:40]) for e in game]
    x,m,_,margins,*_=map(np.asarray,zip(*tune));risks=risk(predict(x,m),margins).sum(axis=1)
    frozen_json(OUT/"design.json",dict(cut=float(np.quantile(risks,.9)),method="Use all observable first open-play pass requests from two separate 20-match medium cohorts unused to fit, tune or test the target estimator. Above the frozen 90th percentile of tuning risk name a plausible runner near the line and offer a carry or a safely onside supporting angle. Inkling may keep its initial pass. Test every eligible position, including successful originals. Resume the same hosted player immediately after the one changed decision. To advance require fewer offsides, at least as many controlled ticks and no worse goals for or against in each cohort, with at least five changed first decisions in each.",groups={s:[p.name for p in sorted(folder(s).glob("match-*.json"))] for s in ("development","confirmation")}))

@lru_cache(maxsize=1)
def cutoff():return json.loads((OUT/"design.json").read_text())["cut"]

def cue(rows,i,key):
    if key not in POWER or not initial_request(rows,i):return None
    s=rows[i]["state"];head=held_key(s)
    if not head or not s["active"] or s["ball"][0]<-.12:return None
    x,m,nominal,margins=geometry(rows,i,key)
    p=predict(x[None],m[None])[0];threat=risk(p,margins);n=int(threat.argmax())
    if threat.sum()<cutoff() or not n or not m[n] or margins[n]<.25 or p[n]<.16:return None
    alt={};mate=None
    outlet=onside_outlet(s,receivers(s,rows[i-1]["state"] if i else None))
    if outlet:
        _,aim,j=outlet
        if j!=n and max(margin(s,j),projection(s,j,5))<-.8:
            if aim!=head:alt[aim]=f"turn toward onside #{j} for a short ground pass";mate=j
            elif key!="p":alt["p"]=f"short ground pass toward onside #{j}";mate=j
    carry=turn(s)
    if carry and carry not in alt:alt[carry]="carry "+KEY_TO_ACTION[carry].replace("_"," ")+" into space"
    if not alt:return None
    phrase=f"Likely receiver #{n} may be offside at the kick. "
    labels={**alt,key:KEY_TO_ACTION[key].replace("_"," ")+f" now, risking the whistle on #{n}"}
    return dict(runner=n,support=mate,nominal=nominal,risk=round(float(threat.sum()),3),key=key,
                text=phrase+" | ".join(f"{k}={v}" for k,v in labels.items()))

def scan(p):
    g=load_match(p);records=[]
    for i,r in enumerate(g["decisions"]):
        event=cue(g["decisions"],i,r["reply"])
        if event:records.append(dict(seed=g["seed"],tick=i,**event))
    return records

def plan(stage):
    prepare();dest=OUT/(stage+"-positions.json")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:
            es=[e for group in pool.map(scan,sorted(folder(stage).glob("match-*.json"))) for e in group]
        save(dest,es)
    return json.loads(dest.read_text())

def first(rows,i,key,f,ask):
    check=cue(rows,i,key)
    assert check and all(check[k]==f[k] for k in check)
    return ask(SYSTEM,check["text"])

def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    es=plan(stage);seeds=sorted({e["seed"] for e in es});src=folder(stage)
    db=DecisionCache(CACHE,"",(src/"sampler-checkpoint.txt").read_text().strip())
    try:rows=collect([src/f"match-{s}.json" for s in seeds],stage,db,OUT,__file__) if es else []
    finally:db.db.close()
    assert len(rows)==len(es)
    counts={}
    for name in ("usual","warning"):
        c=Counter()
        for r in rows:
            v=r["outcomes"][name];c[v["first"][0]]+=1;c["changed"]+=v["buttons"][0]!=r["event"]["key"]
            for k in ("gf","ga","owned_ticks"):c[k]+=v[k]
        counts[name]=c
    a,b=counts["warning"],counts["usual"]
    passed=(a["changed"]>=5 and a["offside"]<b["offside"] and a["owned_ticks"]>=b["owned_ticks"] and a["gf"]>=b["gf"] and a["ga"]<=b["ga"])
    save(OUT/(stage+".json"),dict(positions=len(rows),counts=counts,passed=passed,events=rows))
    print(stage,len(rows),passed,counts,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3],opening=first,output=OUT,variant="warning")
    elif sys.argv[1]=="scan":
        for s in ("development","confirmation"):print(s,len(plan(s)),flush=True)
    else:run(sys.argv[1])
