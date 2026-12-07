"""Train on first controlled touches, then validate on disjoint complete matches against the drop-only read."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from compare_dribble_pursuit import ROOT
from match_store import load_match,save
from restart_flight import launch
from restart_reception import observed
from tactical_context import xy

OUT=ROOT/"runs/hard-development/restart-reception"
HD=OUT.parent

def extract(path):
    g=load_match(path);rows=g["decisions"]
    events={}
    for i,r in enumerate(rows[:-55]):
        start=launch(rows,i)
        if start is None:continue
        if start not in events:
            events[start]=[]
        z=r["state"]
        for j in range(i+1,min(len(rows),i+55)):
            s=rows[j]["state"]
            if s["mode"]!="normal" or s["score"]!=z["score"]:break
            if s["possession"][0]<0:continue
            vec,point,sign=observed(rows,i,start,g["features"]["restart_flight"])
            end=[v*54.4 for v in xy(s["ball"])]
            events[start].append((vec,[end[0]-point[0],(end[1]-point[1])*sign,j-i],s["possession"][0]))
            break
    return [e for e in events.values() if e]

def arrays(games):
    x=[];y=[];h=[];side=[]
    for game in games:
        for event in game:
            for a,b,c in event:
                x.append(a);y.append(b);h.append(1/len(event));side.append(c)
    return np.asarray(x),np.asarray(y),np.asarray(h),np.asarray(side)

def run():
    OUT.mkdir(exist_ok=True)
    train=[p for name in ("return-first-touch","backward-lofts") for stage in ("development","confirmation")
             for level in ("medium","hard") for p in sorted((HD/name/stage/level/"usual").glob("match-*.json"))]
    test=[p for level in ("medium","hard") for p in sorted((HD/"onside-support/development"/level/"usual").glob("match-*.json"))]
    train_seeds={p.stem for p in train};assert train_seeds.isdisjoint(p.stem for p in test)
    design=dict(train=[str(p.relative_to(ROOT)) for p in train],test=[str(p.relative_to(ROOT)) for p in test],
      method="Forecast the displacement between first playable height and first observed controlled touch. Use observable ball flight and the two nearest projected players on each team. Weight each free kick equally. Validate on disjoint recent medium and hard seeds, pooled and on opponent first touches, before trying the forecast with Inkling.")
    save(OUT/"design.json",design)
    with ProcessPoolExecutor(max_workers=4) as pool:
        tr=list(pool.map(extract,train));te=list(pool.map(extract,test))
    X,Y,H,S=arrays(tr)
    mu=np.average(X,axis=0,weights=H);scale=np.sqrt(np.average((X-mu)**2,axis=0,weights=H)).clip(.1)
    def feats(x):return np.column_stack((np.ones(len(x)),((x-mu)/scale).clip(-6,6)))
    a=feats(X);coef=np.linalg.solve(a.T@(H[:,None]*a)+np.diag([0]+[4]*(a.shape[1]-1)),a.T@(H[:,None]*Y))
    report={}
    for name,games in (("train",tr),("test",te)):
        x,y,h,s=arrays(games)
        pred=feats(x)@coef
        def metrics(sel):
            a,b,w=y[sel],pred[sel],h[sel]
            return dict(drop_error_m=round(float(np.average(np.linalg.norm(a[:,:2],axis=1),weights=w)),2),
              reception_error_m=round(float(np.average(np.linalg.norm((a-b)[:,:2],axis=1),weights=w)),2),
              signed_downfield_drop_error=round(float(np.average(a[:,0],weights=w)),2),eta_error_ticks=round(float(np.average(abs(a[:,2]-b[:,2]),weights=w)),2))
        report[name]=dict(matches=len(games),restarts=sum(map(len,games)),all=metrics(np.ones(len(x),dtype=bool)),their_touch=metrics(s==1))
    save(OUT/"model.json",dict(mean=mu.tolist(),scale=scale.tolist(),coef=coef.tolist()))
    save(OUT/"validation.json",report)
    print(report)
if __name__=="__main__":run()
