from collections import Counter
from math import dist,hypot
import json
from scan_early_onside import OUT
from match_store import load_match,save
from passing_targets import held_key
from tactical_context import xy
from turnover_steps import VECTORS

def room(s):
    me=xy(s["ours"][s["active"]]);hx,hy=VECTORS[held_key(s)];size=hypot(hx,hy);hx/=size;hy/=size
    opponents=[(xy(p),xy(u)) for p,u,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    clearance=99
    for t in range(1,11):
        carrier=(me[0]+.65*t*hx/54.4,me[1]+.65*t*hy/54.4)
        for (x,y),(dx,dy) in opponents:
            future=x+dx*min(t,4),y+dy*min(t,4)
            clearance=min(clearance,54.4*dist(carrier,future)-.4*max(0,t-4))
    return round(clearance,2)
if __name__=="__main__":
    pts=json.loads((OUT/"openings.json").read_text());obs=[]
    for game in pts:
        if not game["points"]:continue
        from pathlib import Path
        p=Path(game["path"]);z=load_match(p);level=p.parents[1].name
        rows=json.loads((OUT/level/p.name.replace("match-","seed-")).read_text())["records"]
        for r in rows:
            obs.append(dict(level=level,space=room(z["decisions"][r["i"]]["state"]),**r))
    res={}
    for cut in (1.5,2.5,3.5,5.0):
        group=[r for r in obs if r["space"]<=cut]
        res[str(cut)]={mode:{k:sum(r["outcomes"][mode][k] for r in group) for k in ("target_received","offside","gf","ga")} for mode in ("usual","through_contact")};res[str(cut)]["n"]=len(group)
    save(OUT/"carrying-room.json",res);print(res)
