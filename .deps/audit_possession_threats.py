"""Audit whole opponent possessions in full medium matches from the current checkpoint."""
import json
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_attack_origins import origins
from match_store import load_match,save
from test_central_break import SOURCE,OUT as CENTRAL
from test_turnover_duels import DEST as DUELS
from tactical_context import xy

OUT=SOURCE.parents[2]/"opposing-possession-origins"
def sources():
    paths=[*SOURCE.glob("match-*.json"),*(CENTRAL/"development/usual").glob("match-*.json"),*(CENTRAL/"confirmation/usual").glob("match-*.json"),
           *(DUELS/"development/usual").glob("match-*.json"),*(DUELS/"confirmation/usual").glob("match-*.json")]
    return sorted(paths,key=lambda p:p.name)

def main():
    cases=[];goals=0
    paths=sources()
    for p in paths:
        g=load_match(p);rows=g["decisions"]
        phases,ga=origins(g);goals+=ga
        for c in phases:
            end=c["goal_tick"] or len(rows)
            highest=0;closest=200
            for r in rows[c["tick"]:end]:
                s=r["state"]
                if s["mode"]!="normal" or s["possession"][0]==0:break
                x,y=xy(s["ours"][0]);highest=max(highest,(x+1)*54.4)
                closest=min(closest,(s["ball"][0]+1)*54.4)
            c.update(seed=g["seed"],keeper_furthest=round(highest,1),ball_depth=round(closest,1))
            cases.append(c)
    out={}
    for field,fn in (("origin",lambda c:c["origin"]),("goalkeeper",lambda c:"over 20 m" if c["keeper_furthest"]>=20 else "10 to 20 m" if c["keeper_furthest"]>=10 else "under 10 m")):
        groups={}
        for c in cases:groups.setdefault(fn(c),Counter()).update(possessions=1,box=int(c["box"]),goals=c["goals"])
        out[field]=groups
    assert len(set(p.name for p in paths))==len(paths)
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"audit.json",dict(games=len(paths),total_conceded=goals,attributed=sum(c["goals"] for c in cases),groups=out,goals=[c for c in cases if c["goals"]]))
    print(len(paths),goals,out,flush=True)

if __name__=="__main__":main()
