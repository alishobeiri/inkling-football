"""Measure shot contacts and actual marking geometry in the paired free-kick replays."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import hypot
from pathlib import Path
import json
import sys

from match_store import save
from observe_hosted_restart_receptions import observe
from restart_mark_runner import delivery, intended
from shot_preparation import metres
from verify_restart_recipient import OUT,PARENT


def covered(s,n):
    x,y=metres(s["theirs"][n])
    length=max(.001,hypot(x+54.4,y))
    ux,uy=(-54.4-x)/length,-y/length
    for k,on in enumerate(s["ours_active"]):
        if not k or not on:
            continue
        dx,dy=metres(s["ours"][k])
        ahead=(dx-x)*ux+(dy-y)*uy
        across=abs((dx-x)*uy-(dy-y)*ux)
        if 0<=ahead<=5 and across<=2.5:
            return True
    return False


def marking(game,t,states,touches):
    rows=game["decisions"]
    start=delivery(rows,t)
    assert start is not None
    n=intended(rows,start,json.loads((PARENT/"flight-model.json").read_text()))
    initial=states[0]
    stop=next((j for j,s in enumerate(states[:81]) if s["mode"]!="normal" or
               s["score"]!=initial["score"]),81)
    shots=sum(c["action"]=="shot" and c["touch"]=="kicked" and c["side"]==1 and c["tick"]<stop
              for c in touches)
    first=next((j for j,s in enumerate(states[:stop]) if s["possession"][0]>=0),None)
    return dict(runner=n,opponent_shot=bool(shots),marked=covered(states[first],n) if first is not None else None)


def measure(group):
    design=json.loads((OUT/"design.json").read_text())
    paths=[Path(p) for p in design["sources"][group]]
    (OUT/"reception-contacts"/group).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(partial(observe,output=OUT,metrics=marking),[(group,p) for p in paths]))
    counts={}
    for case in data:
        for m,v in case.items():
            first=v["first"]
            c=counts.setdefault(m,Counter())
            c.update(starts=1, marked_at_reception=v["marked"] is True, receptions_observed=bool(first),
                     opponent_shot_8s=v["opponent_shot"], their_target_first=bool(first and first[1:]==[1,v["runner"]]),
                     our_first=bool(first and first[1]==0), our_secure_2s=bool(first and first[1]==0 and v["secure_two_seconds"]))
    save(OUT/(group+"-contacts.json"),counts)
    print(group,counts,flush=True)


if __name__=="__main__":
    measure(sys.argv[1])
