"""Measure whether a close defender keeps the selected line while the same carrier is advancing."""
from collections import Counter
from math import hypot

from audit_running_balls import fixtures
from check_duel_menus import records
from learn_carrier_turn import OUT
from match_store import load_match,save
from tactical_context import KEYS,xy


def turn_size(a,b):
    i=abs(KEYS.index(a)-KEYS.index(b))
    return 45*min(i,8-i)


def same_runner(s,z):
    return (z["mode"]=="normal" and z["score"]==s["score"] and z["possession"]==s["possession"]
            and z["active"]==s["active"])


def kept_heading(s,z):
    carrier=s["possession"][1]
    vx,vy=xy(s["theirs_direction"][carrier])
    ux,uy=xy(z["theirs_direction"][carrier])
    return vx*ux+vy*uy>.8660254*hypot(vx,vy)*hypot(ux,uy)


def first_turn(rows,t):
    first=rows[t]["reply"]
    s=rows[t]["state"]
    length=0
    for j in range(t+1,min(t+7,len(rows))):
        z=rows[j]["state"]
        if not same_runner(s,z):
            break
        length=j-t
        key=rows[j]["reply"]
        if key in KEYS and turn_size(first,key)>=90:
            return length,j,kept_heading(s,z)
    return length,None,None


def inspect():
    events=[]
    for path in fixtures():
        cases=records(path,"train")
        if not cases:
            continue
        game=load_match(path)
        rows=game["decisions"]
        for r in cases:
            t=r["tick"]
            first=r["observed"]
            if first not in KEYS:
                continue
            length,j,stable=first_turn(rows,t)
            flip=None if j is None else j-t
            events.append(dict(seed=game["seed"],tick=t,first=first,length=length,turned=flip,
                               carrier_kept_heading=stable,original_attack_goal=r["outcomes"]["usual"]["original_attack_goal"]))
    return events


if __name__=="__main__":
    events=inspect()
    counts=Counter(first_directions=len(events))
    for e in events:
        counts["same_duel_one_tick_or_more"]+=e["length"]>=1
        counts["turned_at_least_90_degrees"]+=e["turned"] is not None
        counts["while_carrier_kept_heading"]+=bool(e["carrier_kept_heading"])
        counts["next_tick_while_carrier_kept_heading"]+=e["turned"]==1 and bool(e["carrier_kept_heading"])
        counts["their_attack_scored_after_turn"]+=bool(e["carrier_kept_heading"]) and e["original_attack_goal"]
    out=OUT/"follow-through"
    out.mkdir(exist_ok=True)
    save(out/"audit.json",dict(counts=counts,events=events))
    print(counts,flush=True)
