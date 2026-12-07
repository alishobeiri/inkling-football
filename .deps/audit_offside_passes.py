"""Count opponent free kicks after first pass requests toward a runner near the offside line."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_possession_threats import sources
from match_store import load_match,save
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import xy
from test_central_break import SOURCE

OUT=SOURCE.parents[2]/"onside-passing"
POWER={"p":.16,"l":.38,"h":.44}

def gap(s,n):
    line=max(0,s["ball"][0],sorted(p[0] for j,p in enumerate(s["theirs"]) if s["theirs_active"][j])[-2])
    return (s["ours"][n][0]-line)*54.4

def facts(rows,i,k):
    s=rows[i]["state"];n=s["active"];head=held_key(s)
    if s["mode"]!="normal" or k not in POWER or head is None or s["possession"]!=[0,n] or not n:return None
    mx,my,targets=receivers(s,rows[i-1]["state"] if i else None)
    if len(targets)<2:return None
    rec,_,_=receiver_on_heading(mx,my,targets,head,POWER[k]);margin=gap(s,rec)
    if rec==0 or s["ours"][rec][0]<.015:return None
    return rec,margin

def sample(path):
    g=load_match(path);rows=g["decisions"];cases=[];last=None
    for i,r in enumerate(rows[:-40]):
        s=r["state"];k=r["reply"];n=s["active"]
        if s["mode"]!="normal" or s["possession"]!=[0,n] or last and last[0]!=n:last=None
        if (last and i-last[1]<=12) or k not in POWER:continue
        f=facts(rows,i,k)
        if not f:continue
        last=(n,i);rec,margin=f
        result="still ours or loose";next_tick=None
        for j in range(i+1,i+41):
            z=rows[j]["state"]
            if z["mode"]!="normal":
                if z["mode"]=="free_kick":
                    bx,by=xy(z["ball"])
                    def distance(team):
                        return min(hypot(x-bx,y-by) for p,on in zip(z[team],z[team+"_active"]) if on for x,y in [xy(p)])
                    result="their free kick" if distance("theirs")<distance("ours") else "our free kick"
                else:result=z["mode"]
            elif z["score"]!=s["score"]:result="score"
            elif z["possession"][0]==1:result="intercepted"
            elif z["possession"][0]==0 and z["possession"][1]!=n:result="estimated receiver" if z["possession"][1]==rec else "other teammate"
            else:continue
            next_tick=j;break
        cases.append(dict(seed=g["seed"],tick=i,passer=n,receiver=rec,key=k,margin=round(margin,2),outcome=result,end=next_tick))
    return cases

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:cases=[c for v in pool.map(sample,sources()) for c in v]
    groups=defaultdict(Counter)
    for c in cases:
        k="off by over 1 m" if c["margin"]>1 else "off by up to 1 m" if c["margin"]>0 else "0–1 m on" if c["margin"]> -1 else "onside by over 1 m"
        groups[k].update(events=1);groups[k][c["outcome"]]+=1
    save(OUT/"audit.json",dict(groups=groups,cases=cases));print(groups,flush=True)
if __name__=="__main__":main()
