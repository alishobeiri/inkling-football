"""Distinguish a change of controller during a pass from the teammate who actually gets the ball."""
from collections import Counter
from math import dist, hypot

from central_regain import briefing
from match_store import load_match,save
from passing_targets import held_key
from tactical_context import xy
from test_central_regain import OUT


def flight(rows, i, target):
    s = rows[i]["state"]
    n = s["active"]
    picked = pick_time = loose_time = None
    receiver = "unresolved"
    dead = i
    for j in range(i+1,min(i+51,len(rows))):
        z = rows[j]["state"]
        side,owner = z["possession"]
        if z["score"]!=s["score"] or z["mode"]!="normal":
            receiver="stoppage"
            break
        if side==1:
            receiver="opponent"
            break
        if loose_time is None and side==-1:
            loose_time=j-i
        if picked is None and side==-1 and z["active"]!=n:
            picked,pick_time=z["active"],j-i
        if side==0 and owner!=n:
            receiver=owner
            break
        dead=j
    return dict(target=target,other=receiver,picked=picked,pick_time=pick_time,
                loose_time=loose_time,ticks=j-i,last_before=dead)


if __name__=="__main__":
    from statistics import median
    totals=Counter()
    records=[]
    for path in sorted((OUT/"development/first-touch").glob("match-*.json")):
        game=load_match(path)
        rows=game["decisions"]
        for i,r in enumerate(rows[:-150]):
            cue=briefing(game,i)
            if not cue or cue[2]!="first" or r["reply"]!="p" or cue[3]["target"] is None:
                continue
            f=flight(rows,i,cue[3]["target"])
            f.update(seed=game["seed"],tick=i,aim=cue[3]["aim"],held=held_key(r["state"]))
            records.append(f)
            totals.update(attempts=1, opponent=f["other"]=="opponent",named_received=f["other"]==f["target"])
            if f["picked"] is None:
                totals.update(no_loose_switch=1,opponent_before_switch=f["other"]=="opponent")
                continue
            totals.update(switched_while_loose=1,named_selected=f["picked"]==f["target"],
                          selected_received=f["other"]==f["picked"],opponent_after_switch=f["other"]=="opponent",
                          named_selected_and_received=f["picked"]==f["target"]==f["other"])
    save(OUT/"controller-during-flight.json",dict(counts=totals,cases=records))
    print(totals)
    for group in ("opponent","ours"):
        v=[r for r in records if r["pick_time"] is not None and (r["other"]=="opponent" if group=="opponent" else isinstance(r["other"],int))]
        print(group,len(v),"median seconds from switch to next touch",median(r["ticks"]-r["pick_time"] for r in v)/10 if v else None)
