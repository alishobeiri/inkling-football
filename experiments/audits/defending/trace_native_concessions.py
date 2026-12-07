"""Record the engine's actual touches before each concession in the current qualification."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from attribute_native_offside_touches import FUNCTION,TOUCH,replay_touches
from compare_leading_offsides import OUT as PARENT
from match_store import load_match,save

OUT=PARENT/"native-concessions"
OFFICIAL=Path("runs/staged-reliability/medium/20261203T113232737000Z").resolve()

def scan(args):
    p,folder=args;dest=folder/p.name
    if dest.is_file():return json.loads(dest.read_text())
    g=load_match(p);rows=g["decisions"];goals=[]
    for i,r in enumerate(rows):
        next_state=rows[i+1]["state"] if i+1<len(rows) else g["final_state"]
        if next_state["score"][1]!=r["state"]["score"][1]:goals.append(i+1)
    lines=replay_touches(p,g,set(goals)|{i-1 for i in goals},True)
    events=[];passes={}
    for raw in lines:
        tag,*rest=raw.split()
        if tag=="P":
            tick,ms,team,n,fn,initial,refined,target=map(int,rest[:8])
            passes[ms,team,n]=[initial,refined,target]
        if tag!="T":continue
        tick,ms,team,n,fn,touch=map(int,rest)
        if tick<0:continue
        e=dict(tick=tick,ms=ms,team=team,shirt=n,action=FUNCTION[fn],type=TOUCH[touch])
        if (ms,team,n) in passes:e["targets"]=passes[ms,team,n]
        events.append(e)
    data=dict(seed=g["seed"],score=g["score"],conceded=goals,touches=events)
    save(dest,data);return data

def source(stage):
    if stage=="official":return OFFICIAL
    if stage in ("training_early","training_later"):
        return PARENT/("development" if stage=="training_early" else "confirmation")/"medium/score"
    if stage=="test_new":return PARENT/"follow-original-short-receiver/full-matches/development/medium/usual"
    return PARENT/"contested-regain-decisions/full-matches"/stage/"medium/usual"

def main(stage):
    folder=OUT/stage;folder.mkdir(parents=True,exist_ok=True);ps=sorted(source(stage).glob("match-*.json"))
    assert len(ps)==20
    with ProcessPoolExecutor(max_workers=3) as pool:matches=list(pool.map(scan,[(p,folder) for p in ps]))
    goals=[]
    for g in matches:
        for i in g["conceded"]:
            ts=[e for e in g["touches"] if 0<=i-1-e["tick"]<=100]
            assert ts
            goals.append(dict(seed=g["seed"],tick=i,last=ts[-1],last_opponent=next((e for e in reversed(ts) if e["team"]==1),None),
                              important=[e for j,e in enumerate(ts) if j==0 or j==len(ts)-1 or
                                e["team"]!=ts[j-1]["team"] or e["shirt"]!=ts[j-1]["shirt"] or e["action"] not in ("movement","control","trap")]))
    assert len(goals)==sum(g["score"][1] for g in matches)
    save(OUT/(stage+".json"),dict(matches=len(matches),goals=goals));print(stage,len(goals),flush=True)

if __name__=="__main__":main(sys.argv[1])
