"""Trace the next touch after our goalkeeper briefly owns the ball near the goalmouth."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_possession_threats import sources
from match_store import load_match,save
from test_central_break import SOURCE
from tactical_context import xy

OUT=SOURCE.parents[2]/"keeper-rebounds"
def sample(path):
    g=load_match(path);rr=g["decisions"];cases=[]
    for i in range(1,len(rr)-40):
        s=rr[i]["state"];p=rr[i-1]["state"]
        if (s["mode"]!="normal" or p["mode"]!="normal" or p["score"]!=s["score"] or s["active"]==0 or
            s["possession"][0]!=-1 or p["possession"]!=[0,0] or (1+s["ball"][0])*54.4>11 or abs(s["ball"][1])*83.6>10):continue
        j=i-1
        while j>0 and rr[j-1]["state"]["mode"]=="normal" and rr[j-1]["state"]["possession"]==[0,0]:j-=1
        owner=None;loss=0;goal=0
        for h in range(1,41):
            z=rr[i+h]["state"]
            if z["score"][1]>s["score"][1]:goal=1;loss=h;break
            if z["mode"]!="normal" or z["score"]!=s["score"]:break
            if owner is None and z["possession"][0]!=-1:owner=z["possession"]
        n=s["active"];x,y=xy(s["ours"][n]);bx,by=xy(s["ball"])
        nearby=min(hypot(px-bx,py-by)*54.4 for on,pos in zip(s["theirs_active"],s["theirs"]) if on for px,py in [xy(pos)])
        cases.append(dict(seed=g["seed"],tick=i,duration=i-j,shirt=n,buttons=[r["reply"] for r in rr[i-1:i+5]],gap=round(hypot(x-bx,y-by)*54.4,1),opponent=round(nearby,1),owner=owner,goal=goal,goal_after=loss))
    return cases

def main():
    paths=sources()+[p for parent in ("20261202T095958104684Z","20261202T100026061710Z") for p in (ROOT/"runs/staged-reliability/medium"/parent).glob("match-*.json")]
    with ProcessPoolExecutor(max_workers=4) as pool:rows=[c for result in pool.map(sample,paths) for c in result]
    groups={}
    for key,pred in (("all",lambda r:True),("brief",lambda r:r["duration"]<=3),("under_pressure",lambda r:r["duration"]<=3 and r["opponent"]<=6)):
        z=[r for r in rows if pred(r)];groups[key]=dict(events=len(z),goals=sum(r["goal"] for r in z),next_opponent=sum(bool(r["owner"] and r["owner"][0]==1) for r in z))
    OUT.mkdir(exist_ok=True);save(OUT/"audit.json",dict(matches=len(paths),groups=groups,cases=rows));print(groups,flush=True)

if __name__=="__main__":main()
