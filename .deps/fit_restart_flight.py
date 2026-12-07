"""Forecast the first playable descent after a long opposing free kick on disjoint match seeds."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from restart_flight import launch,flight_features
from tactical_context import xy
from test_central_break import SOURCE,OUT as CENTRAL
from test_turnover_duels import DEST as DUEL

OUT=SOURCE.parents[2]/"long-free-kick"

def extract(path):
    g=load_match(path);rows=g["decisions"];events={}
    for i,r in enumerate(rows[:-35]):
        j=launch(rows,i)
        if j is None:continue
        s=r["state"]
        for nxt in rows[i+1:i+36]:
            n=nxt["state"]
            if n["mode"]!="normal" or n["score"]!=s["score"] or n["possession"][0]!=-1:break
            if n["ball"][2]<=1.65 and n["ball_direction"][2]<0:
                pos,dt,f=flight_features(rows,i,j);end=[a*54.4 for a in xy(n["ball"])]
                events.setdefault(j,[]).append(dict(tick=i,f=f,eta=dt,dx=end[0]-pos[0],dy=end[1]-pos[1]));break
    return events

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train=sorted((SOURCE.parent/"matches/trained").glob("match-*.json"))+sorted((CENTRAL/"confirmation/usual").glob("match-*.json"))
    test=sorted((DUEL/"confirmation/usual").glob("match-*.json"))
    assert len(train)==80 and len(test)==40
    with ProcessPoolExecutor(max_workers=4) as pool:allgames=list(pool.map(extract,train+test))
    def data(games):
        xs=[];ys=[];weights=[];times=[];events=0
        for game in games:
            for rows in game.values():
                events+=1
                for q in rows:
                    xs.append(q["f"]);ys.append([q["dx"],q["dy"]]);weights.append(1/len(rows));times.append(q["eta"])
        return np.asarray(xs),np.asarray(ys),np.asarray(weights),np.asarray(times),events
    x,y,h,_,n=data(allgames[:80]);reg=np.eye(x.shape[1])*.3
    w=np.linalg.solve(x.T@(h[:,None]*x)+reg,x.T@(h[:,None]*y))
    cfg=dict(weights=w.T.tolist(),training_kicks=n)
    save(OUT/"flight.json",cfg);p=OUT/"flight.json"
    x,y,h,t,n=data(allgames[80:]);pred=x@w;err=np.linalg.norm(pred-y,axis=1);simple=np.linalg.norm(x[:,1:3]-y,axis=1)
    vals={}
    for k,mask in (("all",t>=0),("early",t>=10),("late",t<10)):
        z=h[mask];vals[k]=dict(predictions=int(mask.sum()),mean_error_m=float(np.average(err[mask],weights=z)),unfitted_error_m=float(np.average(simple[mask],weights=z)),within_3m=float(np.average(err[mask]<=3,weights=z)))
    save(OUT/"validation.json",dict(test_kicks=n,measurements=vals,path=str(p.relative_to(ROOT)),sha256=sha256(p.read_bytes()).hexdigest()))
    print(cfg["training_kicks"],n,vals,flush=True)

if __name__=="__main__":main()
