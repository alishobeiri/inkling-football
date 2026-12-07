"""Count repeated action menus near our box and which precede a goal or sustained regain."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from player_context import messages_at
from phase_controls import keys_for,options
from sampling_protocol import displayed_keys

OUT=ROOT/"runs/hard-development/terminal-menu"
PATHS=[("onside-support/development","usual"),("restart-reception/paired/development","usual"),("restart-reception/likely-opponent/development","usual")]

def sample(path):
    g=load_match(path); rows=g["decisions"]+[dict(state=g["final_state"])]
    counts=defaultdict(Counter);events=[];last={}
    for i,r in enumerate(rows[:-1]):
        s=r["state"];n=s["active"]
        if s["mode"]!="normal" or s["possession"][0]!=1 or not n or not -.995<s["ball"][0]<-.28 or abs(s["ball"][1])*83.6>25:continue
        obs=messages_at(g,i)[-1]["content"]
        keys=list(displayed_keys(obs,keys_for(*options(g["features"]))))
        if len(keys)!=2:continue
        ks=(r["reply"],next(k for k in keys if k!=r["reply"]))
        # One exposure per pair per attack segment, rather than counting a repeated command every tick.
        if i-last.get(ks,-100)<60:continue
        last[ks]=i
        end="ongoing";streak=0
        for j in range(i+1,min(i+81,len(rows))):
            z=rows[j]["state"]
            if z["score"]!=s["score"]:
                end="ga" if z["score"][1]>s["score"][1] else "gf";break
            if z["mode"]!="normal":end=z["mode"];break
            streak=streak+1 if z["possession"][0]==0 else 0
            if streak>=4:end="regain";break
        counts[ks].update(n=1);counts[ks][end]+=1
        events.append(dict(seed=g['seed'],i=i,primary=ks[0],alternative=ks[1],end=end))
    return counts,events

def main():
    OUT.mkdir(exist_ok=True)
    paths=[p for folder,mode in PATHS for lvl in ("hard","medium") for p in sorted((OUT.parent/folder/lvl/mode).glob("match-*.json"))]
    total=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for counts,_ in pool.map(sample,paths):
            for k,v in counts.items():total[k].update(v)
    ranks=sorted(total.items(),key=lambda x:x[1].get("ga",0),reverse=True)
    print([(k,c["n"],c["ga"],c["regain"]) for k,c in ranks[:28]],flush=True)
    save(OUT/"exposures.json",dict(fixtures=[str(p.relative_to(ROOT)) for p in paths],menus=[dict(first=k[0],other=k[1],counts=v) for k,v in ranks]))

if __name__=="__main__":main()
