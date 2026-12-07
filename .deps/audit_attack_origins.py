"""Count the origin of opponent possessions reaching goal in frozen medium games."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from tactical_context import xy

SOURCE=ROOT/"runs/tinker-imitation/concession-risk"
OUT=SOURCE/"attack-origins"
KICKS={"h":"high pass","l":"long pass","p":"short pass","s":"shot"}


def origins(game):
    rows=game["decisions"]+[dict(state=game["final_state"])]
    last_side=None;last_us=None;restart="open";last_mode=None;last_score=None
    start=None;phases=[];goals=0
    for t,row in enumerate(rows):
        s=row["state"];side,player=s["possession"]
        scored=last_score is not None and s["score"][1]>last_score[1]
        if scored:
            goals+=1
            if start:start["goals"]+=1;start["goal_tick"]=t
        if s["mode"]!="normal" or (last_score is not None and s["score"]!=last_score):
            if start:phases.append(start);start=None
            last_us=None;last_side=None
            restart=s["mode"] if s["mode"]!="normal" else "open"
        last_score=s["score"]
        last_mode=s["mode"]
        if s["mode"]!="normal":continue
        if side==0:
            if start:phases.append(start);start=None
            last_us=t;last_side=0;restart="open"
        elif side==1:
            if start is None:
                origin=restart
                if last_us is not None and last_side==0:
                    origin="lost control"
                    for j in range(last_us,max(-1,last_us-31),-1):
                        st=rows[j]["state"];k=rows[j].get("reply")
                        if st["mode"]!="normal" or st["possession"][0]==1:break
                        if k in KICKS and st["possession"]==[0,st["active"]]:
                            origin="after our "+KICKS[k];break
                x,y=xy(s["ball"])
                start=dict(origin=origin,tick=t,start_x=x*54.4,start_y=y*54.4,goals=0,
                           start_player=player,box=False,receivers=[],goal_tick=None)
            last_side=1
            if start["receivers"][-1:]!=[player]:start["receivers"].append(player)
            x,y=xy(s["ball"])
            if x*54.4<=-37.9 and abs(y)*54.4<=20.16:start["box"]=True
    if start:phases.append(start)
    return phases,goals


def main():
    OUT.mkdir(exist_ok=True)
    sig=sha256((SOURCE/"frozen/features.json").read_bytes()).digest()
    paths={}
    for f in sorted(SOURCE.rglob("features.json")):
        if f.parent.name not in ("usual","frozen","players-top20") or sha256(f.read_bytes()).digest()!=sig:continue
        for p in sorted(f.parent.glob("match-*.json")):paths.setdefault(p.stem,p)
    totals=defaultdict(Counter);events=[];n=missed=0
    for p in paths.values():
        g=load_match(p)
        if g["frames"]!=3001 or len(g["decisions"])!=3001:continue
        phases,goals=origins(g);n+=1
        assert goals==g["score"][1]
        missed+=goals-sum(c["goals"] for c in phases)
        for phase in phases:
            c=totals[phase["origin"]];c["possessions"]+=1;c["reached_box"]+=int(phase["box"]);c["goals"]+=phase["goals"]
            if phase["goals"]:events.append(dict(seed=g["seed"],**phase))
    save(OUT/"audit.json",dict(matches=n,goals_without_an_observed_opposing_possession=missed,origins=totals,goals=events))
    print(n,missed,dict(totals),flush=True)


if __name__=="__main__":main()
