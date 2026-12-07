"""Test whether the visible ball race predicts an opponent touch within four native ticks."""
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from tactical_context import xy
from turnover_steps import imminent_touch
from test_central_break import SOURCE,OUT as CENTRAL
from test_turnover_duels import DEST as MATCHES

OUT=MATCHES/"touch-forecast"
FIELDS=["ball height","vertical velocity","ball speed","loose ticks","opponent speed","current gap","opponent gap two ticks",
        "opponent gap four ticks","our nearest now","our nearest two ticks","our nearest four ticks","opponent approach speed",
        "ball progress toward opponent","nearest other opponent"]


def encode(s,receiver,age):
    bx,by=xy(s["ball"]);vx,vy=xy(s["ball_direction"]);x,y=xy(s["theirs"][receiver]);ux,uy=xy(s["theirs_direction"][receiver])
    dx,dy=x-bx,y-by;gap=max(.0001,hypot(dx,dy))
    their=[hypot(dx+(ux-vx)*dt,dy+(uy-vy)*dt)*54.4 for dt in (0,2,4)]
    ours=[]
    for dt in (0,2,4):
        distances=[]
        for i,p in enumerate(s["ours"]):
            if s["ours_active"][i]:
                ox,oy=xy(p);wx,wy=xy(s["ours_direction"][i])
                distances.append(hypot(ox-bx+(wx-vx)*dt,oy-by+(wy-vy)*dt)*54.4)
        ours.append(min(distances))
    others=min(hypot(ox-bx,oy-by)*54.4 for i,p in enumerate(s["theirs"]) if i!=receiver and s["theirs_active"][i] for ox,oy in [xy(p)])
    return [s["ball"][2],s["ball_direction"][2],hypot(vx,vy)*54.4,min(25,age),hypot(ux,uy)*54.4,*their,*ours,
            -(ux*dx+uy*dy)*54.4/gap,(vx*dx+vy*dy)*54.4/gap,others]


def sample(path):
    g=load_match(path);rows=g["decisions"];samples=[];age=0;seen=False
    for i,r in enumerate(rows[:-4]):
        s=r["state"]
        if s["mode"]!="normal" or s["possession"][0]!=-1:
            age=0;seen=False;continue
        age+=1
        if not s["active"] or seen:continue
        v=imminent_touch(rows,i)
        if v is None:continue
        seen=True
        label=False
        for q in rows[i+1:i+5]:
            z=q["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:break
            if z["possession"][0]!=-1:
                label=z["possession"][0]==1;break
        samples.append((g["seed"],i,encode(s,v[0],age),label))
    return samples


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))


def report(y,score,threshold):
    sel=score>=threshold
    n=int(sel.sum());tp=int(y[sel].sum())
    return dict(eligible=len(y),actual=int(y.sum()),selected=n,correct=tp,
                precision=round(tp/n,3) if n else None,recall=round(tp/max(1,int(y.sum())),3))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=sorted((SOURCE.parent/"matches/trained").glob("match-*.json"))+sorted((CENTRAL/"confirmation/usual").glob("match-*.json"))
    reserved=sorted((MATCHES/"confirmation/usual").glob("match-*.json"))
    assert len(paths)==80 and len(reserved)==40
    save(OUT/"design.json",dict(fields=FIELDS,train=[p.name for p in paths[:60]],validation=[p.name for p in paths[60:]],
         test=[p.name for p in reserved],criterion="At the first forecast in each loose-ball spell after our possession, will their team make the next touch in the following four ticks? Use only current motion and preceding ticks. Choose the lowest threshold reaching 75% validation precision, with >=20 selected and at least 15% retained. Require the same precision and retention on 40 reserved matches."))
    with ProcessPoolExecutor(max_workers=4) as pool:cases=list(pool.map(sample,paths+reserved))
    def matrix(start,end):
        rows=[c for match in cases[start:end] for c in match]
        return np.array([c[2] for c in rows]),np.array([int(c[3]) for c in rows])
    x,y=matrix(0,60)
    mean=x.mean(0);scale=x.std(0).clip(.001)
    def features(a):return np.c_[np.ones(len(a)),np.clip((a-mean)/scale,-7,7)]
    z=features(x);w=np.zeros(z.shape[1])
    for _ in range(30):
        p=sigmoid(z@w);ridge=np.diag([0]+[3]*(len(w)-1))
        dw=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+ridge,z.T@(p-y)+ridge@w)
        w-=dw
        if np.linalg.norm(dw)<1e-6:break
    x,y=matrix(60,80);pred=sigmoid(features(x)@w)
    eligible=[t for t in (.5,.55,.6,.65,.7,.75,.8,.85,.9) for r in [report(y,pred,t)] if r["precision"] is not None and r["precision"]>=.75 and r["selected"]>=max(20,.15*len(y))]
    threshold=eligible[0] if eligible else None
    results={}
    for split,lo,hi in (("train",0,60),("validation",60,80),("test",80,120)):
        x,y=matrix(lo,hi);pred=sigmoid(features(x)@w)
        results[split]=dict(existing=report(y,pred,0),selected=report(y,pred,threshold) if threshold is not None else None)
    test=results["test"]["selected"]
    validated=bool(test and test["selected"]>=max(20,.15*test["eligible"]) and test["precision"]>=.75)
    save(OUT/"result.json",dict(threshold=threshold,validated=validated,results=results))
    if validated:save(OUT/"weights.json",dict(fields=FIELDS,mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),threshold=threshold))
    print(threshold,validated,results,flush=True)


if __name__=="__main__":main()
