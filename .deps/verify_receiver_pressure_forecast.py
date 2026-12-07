"""Check the marked-receiver forecast against opponents' actual next six positions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

import numpy as np

from match_store import load_match,save
from short_pass_projection import projected
from shot_preparation import metres
from test_receivers_in_motion import OUT
from validate_player_location_values import OUT as VERIFIED,held_out


def measure(p):
    g=load_match(p)
    rows=g["decisions"]
    verified=json.loads((VERIFIED/"receptions"/p.name.replace("match-","seed-")).read_text())["receipts"]
    results=[]
    for r in verified:
        t,n=r["tick"],r["shirt"]
        s=rows[t]["state"]
        if not n or s["active"]!=n:
            continue
        next_s=[row["state"] for row in rows[t+1:t+7]]
        if any(q["mode"]!="normal" or q["score"]!=s["score"] for q in next_s):
            continue
        here=metres(s["ours"][n])
        rivals=[k for k,on in enumerate(s["theirs_active"]) if on]
        current=min(dist(here,projected(s,"theirs",k,0)) for k in rivals)
        if current>6.5:
            continue
        forecast=min(dist(here,projected(s,"theirs",k,j)) for k in rivals for j in range(1,7))
        actual=min(dist(here,metres(q["theirs"][k])) for q in next_s for k in rivals)
        results.append((current,forecast,actual))
    return results


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        games=list(pool.map(measure,held_out()))
    data=np.array([row for g in games for row in g])
    scores={}
    for i,label in enumerate(("current_gap","projected_gap")):
        pred=data[:,i]<=2;truth=data[:,2]<=2
        scores[label]=dict(mean_absolute_error_metres=float(np.abs(data[:,i]-data[:,2]).mean()),
            true_positive=int(np.count_nonzero(pred&truth)),false_positive=int(np.count_nonzero(pred&~truth)),
            false_negative=int(np.count_nonzero(~pred&truth)),true_negative=int(np.count_nonzero(~pred&~truth)))
    report=dict(matches=len(games),receptions=len(data),scores=scores,method=
        "On verified outfield receptions with a marker within 6.5 m and six further open-play ticks, forecast minimum "
        "opponent distance to the receiver's original spot. Compare current distance and constant observed opponent "
        "velocity with actual opponent locations over those six ticks, including after a receiver moves or passes. "
        "This measures prediction of where opponents move under the archived policy.")
    save(OUT/"closing-pressure"/"forecast-validation.json",report)
    print(report["receptions"],scores,flush=True)


if __name__=="__main__":
    main()
