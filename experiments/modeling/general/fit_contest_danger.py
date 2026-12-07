"""Estimate the chance of conceding after a contested touch, using only visible pre-touch geometry."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from math import dist, hypot
import sys
import numpy as np

from probe_contested_outlet import OUT, ROOT, SPAN, positions
from fit_offside_attempt import fit
from match_store import load_match, save
from offside_attempt import log_odds
from tactical_context import xy

DEST = OUT / "forecast"
def metres(v):
    a,b=xy(v)
    return a*54.4,b*54.4

def features(s):
    ball=metres(s["ball"]); bv=metres(s["ball_direction"]); n=s["active"]
    sign=1 if ball[1]>=0 else -1
    team=[metres(p) for p in s["ours"]]
    rival=[metres(p) for p in s["theirs"]]
    nearest=min((i for i,on in enumerate(s["theirs_active"]) if on),key=lambda i:dist(ball,rival[i]))
    me,opp=team[n],rival[nearest]
    mv=metres(s["ours_direction"][n]);ov=metres(s["theirs_direction"][nearest])
    support=[q for i,q in enumerate(team) if i not in (0,n) and s["ours_active"][i]]
    others=[q for i,q in enumerate(rival) if i!=nearest and s["theirs_active"][i]]
    goal=(-54.4,0)
    v=[ball[0],abs(ball[1]),dist(ball,goal),s["ball"][2],bv[0],sign*bv[1],s["ball_direction"][2],
       float(s["possession"]==[0,n]),dist(me,ball),dist(opp,ball),dist(me,opp),me[0]-opp[0],
       mv[0],sign*mv[1],ov[0],sign*ov[1],dist(ball,team[0]),min(dist(ball,q) for q in support),
       min(dist(ball,q) for q in others),sum(q[0]<ball[0] and abs(q[1]-ball[1])<12 for q in support),
       sum(q[0]<ball[0]+5 and abs(q[1])<14 for q in others)]
    for t in (2,5):
        b=tuple(a+t*k for a,k in zip(ball,bv))
        gaps=[dist(b,tuple(a+t*k for a,k in zip(p,u))) for p,u in ((me,mv),(opp,ov))]
        v.extend([*gaps,gaps[0]-gaps[1]])
    return [round(a,4) for a in v]

def build_one(path):
    g=load_match(path);rows=g["decisions"];level=path.parents[1].name;seed=g["seed"]
    result=[]
    for i in positions(g,"archive"):
        s=rows[i]["state"];sc=s["score"];ga=0;danger=False
        for j in range(i+1,i+1+SPAN):
            z=rows[j]["state"]
            if z["score"]!=sc:
                ga=int(z["score"][1]>sc[1]);break
            if z["mode"]=="normal" and z["possession"][0]==1:
                x,y=metres(z["ball"])
                danger|=x < -39 and abs(y)<12
        result.append(dict(x=features(s),ga=ga,danger=bool(danger or ga),seed=seed,level=level,tick=i))
    return result

def split(seed):
    number=int.from_bytes(hashlib.sha256(f"contest geometry v1 {seed}".encode()).digest()[:4],"big")%10
    return "train" if number<6 else "tune" if number<8 else "test"

def run():
    DEST.mkdir(exist_ok=True)
    paths={}
    for p in sorted((ROOT/"runs/hard-development").glob("**/usual/match-*.json")):
        level=p.parents[1].name;seed=int(p.stem.split("-")[-1])
        if level in ("medium","hard") and 15000<=seed<16225:paths.setdefault((level,seed),p)
    archive=DEST/"archive.json"
    if not archive.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            all_rows=[r for group in pool.map(build_one,paths.values(),chunksize=4) for r in group]
        save(archive,dict(fixtures=len(paths),records=all_rows))
    rows=json.loads(archive.read_text())["records"]
    splits={l:[r for r in rows if split(r["seed"])==l] for l in ("train","tune","test")}
    train=splits["train"]
    model=fit(np.array([r["x"] for r in train]),np.array([r["ga"] for r in train],float))
    cut=float(np.quantile([log_odds(r["x"],model) for r in splits["tune"]],.75))
    base=np.mean([r["ga"] for r in train])
    metrics={}
    for name,rs in splits.items():
        odds=np.array([log_odds(r["x"],model) for r in rs]);prob=1/(1+np.exp(-odds))
        goals=np.array([r["ga"] for r in rs]);danger=np.array([r["danger"] for r in rs])
        high=odds>=cut
        metrics[name]=dict(fixtures=len({(r["seed"],r["level"]) for r in rs}),positions=len(rs),
            goals=int(goals.sum()),high=int(high.sum()),high_goals=int(goals[high].sum()),
            goal_rate=float(goals.mean()),high_goal_rate=float(goals[high].mean()),
            danger_rate=float(danger.mean()),high_danger_rate=float(danger[high].mean()),
            brier=float(np.mean((prob-goals)**2)),constant_brier=float(np.mean((base-goals)**2)))
    v=metrics["test"]
    passed=v["high_goal_rate"]>=2*v["goal_rate"] and v["brier"]<v["constant_brier"]
    save(DEST/"validation.json",dict(model=model,cut=cut,passed=passed,metrics=metrics,
         design="First nonoverlapping contest per 100 ticks, current state only. Same seed has the same split on both difficulties. Fit on the older usual policies, set top-quartile threshold on tune. Require double held-out goal rate in warned states and smaller Brier loss than training prevalence."))
    print(passed,metrics,flush=True)
if __name__=="__main__":run()
