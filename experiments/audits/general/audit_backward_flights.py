"""Count observed backward aerial pass flights and their outcomes in full native games."""
from collections import Counter
from math import dist,hypot
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from passing_targets import held_key
from tactical_context import xy

OUT=ROOT/"runs/hard-development/backward-lofts"


def flights(game):
    rows=game["decisions"]+[dict(state=game["final_state"])]
    last=-1
    for i in range(1,len(rows)):
        before,after=rows[i-1]["state"],rows[i]["state"]
        side,n=before["possession"]
        if (side!=0 or before["active"]!=n or before["mode"]!="normal" or after["mode"]!="normal"
                or after["score"]!=before["score"] or after["possession"]!=[-1,-1]):continue
        vx,vy=xy(after["ball_direction"])
        if vx*54.4>-.35 or hypot(vx,vy)*54.4<.8 or dist((vx,vy),xy(before["ball_direction"]))*54.4<.55:continue
        requests=[]
        for j in range(i-1,max(last,i-19,-1),-1):
            z=rows[j]["state"]
            if z["score"]!=before["score"] or z["mode"]!="normal" or z["possession"]!=[0,n]:break
            if rows[j]["reply"] in ("p","h","l","s"):requests.append((j,rows[j]["reply"]))
        if not requests or requests[-1][1]=="s":continue
        last=i
        peak=0.
        end="unresolved"
        dx=0.
        for j in range(i,min(i+81,len(rows))):
            z=rows[j]["state"]
            if z["score"]!=before["score"]:
                end="goal_against_before_next_possession" if z["score"][1]>before["score"][1] else "scored"
                break
            if z["mode"]!="normal":
                end="own_end_corner" if z["mode"]=="corner" and z["ball"][0]<0 else "stoppage"
                break
            dx=(z["ball"][0]-before["ball"][0])*54.4
            peak=max(peak,z["ball"][2])
            if z["possession"][0]>=0:
                end=("opponent" if z["possession"][0]==1 else "same_player" if z["possession"][1]==n else "teammate")
                break
        if dx>-3 or peak<1.5:continue
        first=requests[-1]
        yield dict(seed=game["seed"],frame=i,first_button=first[1],first_frame=first[0],last_button=requests[0][1],
                   passer=n,start_x=before["ball"][0],start_y=before["ball"][1],
                   heading=held_key(before),peak_m=round(peak,2),back_metres=round(-dx,1),outcome=end)


def main(folder,destination):
    cases=[]
    paths=sorted(folder.glob("match-*.json"))
    assert paths
    for p in paths:
        g=load_match(p)
        assert g["finished"] and len(g["decisions"])==3001
        cases.extend(flights(g))
    groups={}
    for label,subset in (("all",cases),("own_half",[c for c in cases if c["start_x"]<0])):
        groups[label]=dict(count=len(subset),first_button=Counter(c["first_button"] for c in subset),
                           outcome=Counter(c["outcome"] for c in subset))
    destination.parent.mkdir(exist_ok=True,parents=True)
    save(destination,dict(matches=len(paths),groups=groups,cases=cases))
    print(folder,groups,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
