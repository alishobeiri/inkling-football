"""Attribute the immediate outcome to the first changed pass choice in each paired fixture."""
from pathlib import Path
import json
import sys
from match_store import load_match, save
from test_progressive_onside_outlet import OUT


def first(g,i,whistled):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    s=rows[i]["state"];owner=s["active"];first=None;held=0;spell=True
    for j in range(i+1,min(i+131,len(rows))):
        z=rows[j]["state"];side,n=z["possession"]
        if z["score"]!=s["score"]:
            first=first or ["goal" if z["score"][0]>s["score"][0] else "conceded",j,None];break
        if z["mode"]!="normal":
            first=first or ["offside" if j-1 in whistled else "stoppage",j,None];spell=False
        elif side==1:
            first=first or ["opponent",j,n];spell=False
        elif side==0:
            if spell:held+=1
            if n!=owner:first=first or ["completed",j,n]
    return dict(first=first or ["unresolved",j,None],held_ticks=held,goals_for=z["score"][0]-s["score"][0],
                against=z["score"][1]-s["score"][1])


def main(variant,stage):
    root=OUT/variant/"full-matches"/stage
    pairs=json.loads(root.with_suffix(".json").read_text())["changes"];out=[]
    for c in pairs:
        seed,i=c["seed"],c["tick"];rows={}
        for arm in ("usual","outlet"):
            g=load_match(root/"medium"/arm/f"match-{seed}.json")
            w={e["decision"] for e in json.loads((root/"referee"/f"medium-{arm}-match-{seed}.json").read_text())["offsides"] if e["awarded_to"]==1}
            rows[arm]=first(g,i,w)
            s=g["decisions"][i]["state"]
            if arm=="usual":before=s
            else:
                assert s==before
                marker=g["decisions"][i]["outlet_check"]
                opened=marker.get("opened")
                if not opened:opened=g["decisions"][marker["follows"]]["outlet_check"]["opened"]
        out.append(dict(seed=seed,tick=i,name=opened["outlet"]["shirt"],**rows))
    save(root/"first-changed-passes.json",out)
    print(variant,stage,[(r["seed"],r["name"],r["usual"]["first"],r["outlet"]["first"],r["usual"]["goals_for"],r["outlet"]["goals_for"]) for r in out],flush=True)


if __name__=="__main__":main(*sys.argv[1:3])
