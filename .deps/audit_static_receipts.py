"""Measure giveaways after a receiver keeps the ball while a defender is close."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

import numpy as np

from match_store import load_match,save
from shot_preparation import metres
from test_receivers_in_motion import OUT
from validate_player_location_values import OUT as RECEIPTS,held_out


def audit(path):
    g=load_match(path)
    obs=[r["state"] for r in g["decisions"]]+[g["final_state"]]
    receipts=json.loads((RECEIPTS/"receptions"/path.name.replace("match-","seed-")).read_text())["receipts"]
    groups=Counter()
    for r in receipts:
        t,n=r["tick"],r["shirt"]
        s=obs[t]
        assert s["possession"]==[0,n] and s["mode"]=="normal"
        if not n or s["active"]!=n:
            continue
        groups["controlled_receptions"]+=1
        spell=obs[t:t+6]
        if any(v["score"]!=s["score"] or v["mode"]!="normal" or v["possession"]!=[0,n] for v in spell):
            continue
        now=spell[-1]
        point=metres(now["ours"][n])
        gap=min(dist(point,metres(pos)) for pos,on in zip(now["theirs"],now["theirs_active"]) if on)
        if gap>3:
            continue
        travel=sum(dist(metres(a["ours"][n]),metres(b["ours"][n])) for a,b in zip(spell,spell[1:]))
        group="under_one_metre" if travel<1 else "at_least_one_metre"
        groups[group]+=1
        for z in obs[t+6:t+21]:
            if z["score"]!=s["score"] or z["mode"]!="normal":
                groups[group+"_loss"]+=z["score"][1]>s["score"][1]
                break
            if z["possession"][0]==1:
                groups[group+"_loss"]+=1
                break
    return groups


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        games=list(pool.map(audit,held_out()))
    totals=sum(games,Counter())
    keys=("under_one_metre","at_least_one_metre")
    a=np.array([[g[k] for k in (keys[0],keys[0]+"_loss",keys[1],keys[1]+"_loss")] for g in games])
    rng=np.random.default_rng(12823)
    draws=a[rng.integers(len(games),size=(5000,len(games)))].sum(axis=1)
    draws=draws[(draws[:,0]>0)&(draws[:,2]>0)]
    uncertainty=np.quantile(draws[:,1]/draws[:,0]-draws[:,3]/draws[:,2],[.025,.975]).tolist() if len(draws) else None
    report=dict(matches=len(games),counts=totals,loss_difference_interval=uncertainty,method=
        "Use native-verified completed outfield receptions with user control. Start comparing only after the receiver "
        "has remained in continuous possession for half a second and a defender is within 3 m. Group by actual path "
        "length during those five ticks. Count opponent control or a conceded goal in the next 1.5 seconds before "
        "a goal or restart; successful early releases and immediate turnovers before half a second are outside the "
        "comparison. Bootstrap whole matches. This is observational and does not establish what movement caused.")
    save(OUT/"pressured-receipt-audit.json",report)
    print(totals,uncertainty,flush=True)


if __name__=="__main__":
    main()
