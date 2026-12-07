"""Measure the next two seconds after a receiver had half a second to move or release the ball."""
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from attribute_native_offside_touches import FUNCTION,TOUCH
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from hard_event_metrics import measure
from match_store import save
from shot_preparation import metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"receiving-under-pressure"


def receiver_read(states,contacts,t,m):
    tick=t+m["receipt"]
    n=m["receiver"]
    first=states[tick]
    point=metres(first["ours"][n])
    pressure=min(dist(point,metres(p)) for p,on in zip(first["theirs"],first["theirs_active"]) if on)
    held=all(s["mode"]=="normal" and s["score"]==first["score"] and s["possession"]==[0,n]
             for s in states[tick:tick+6])
    release_end=next((i for i in range(tick+1,tick+6) if states[i]["mode"]!="normal" or
                      states[i]["score"]!=first["score"] or states[i]["possession"][0]>=0 and
                      states[i]["possession"]!=[0,n]),tick+5)
    early_kick=any(tick<=e["tick"]<release_end and e["shirt"]==n and e["team"]==0 and
                   e["kind"]==0 and e["action"] in (4,5,6,7,8) for e in contacts)
    r=dict(tick=tick,shirt=n,nearest_opponent=pressure,quick_release=early_kick,
           same_shirt_for_half_second=held,zone="own half" if point[0]<0 else "attacking half")
    if not held or r["quick_release"]:
        return r
    at=tick+5
    end=at+20
    covered=states[at]
    r["metres_moved"]=dist(point,metres(covered["ours"][n]))
    r["opponent_within_3m"]=min(dist(metres(covered["ours"][n]),metres(p)) for p,on in
                                 zip(covered["theirs"],covered["theirs_active"]) if on)<=3
    terminal=next((i for i in range(at+1,end+1) if states[i]["mode"]!="normal" or
                   states[i]["score"]!=first["score"] or states[i]["possession"][0]==1),end+1)
    r["lost"]=terminal<=end and states[terminal]["mode"]=="normal" and states[terminal]["score"]==first["score"] and states[terminal]["possession"][0]==1
    r["shot"]=any(e["team"]==0 and e["action"]==8 and e["kind"]==0 and at<=e["tick"]<min(terminal,end) for e in contacts)
    origin=metres(covered["ball"])[0]
    r["progress"]=any(s["possession"][0]==0 and metres(s["ball"])[0]>=origin+5 for s in states[at+1:terminal])
    return r


def inspect(job):
    group,path=job
    source=trace_path(group,path)
    dest=OUT/group/path.name
    stamp=signature(source)
    if dest.exists():
        r=read(dest)
        check(r["source"]==stamp,"Different receiving match")
        return r
    d=load(source)
    states,touches=d["states"],d["touches"]
    ticks=[e["tick"] for e in touches]
    events=[]
    censored=0
    for idx,k in enumerate(touches):
        t=k["tick"]
        s=states[t]
        if k["team"] or k["kind"] or k["action"] not in (4,5,6) or s["mode"]!="normal" or k["shirt"]!=s["active"]:
            continue
        if t+55>=len(states):
            censored+=1
            continue
        contacts=touches[idx:bisect_left(ticks,t+55)]
        mapped=[dict(step=e["tick"]-t+1,team=e["team"],shirt=e["shirt"],type=TOUCH[e["kind"]],
                     action=FUNCTION[e["action"]],target=e["target"]) for e in contacts if e["tick"]<t+30]
        # A one-touch redirection can happen between sampled states.
        again=next((e["tick"] for e in contacts[1:] if e["kind"]==0 and e["action"] in (4,5,6,7,8)),t+30)
        window=min(t+30,again)-t
        m=measure(s,states[t+1:t+window+1],mapped,"passing") if window else {}
        r=dict(tick=t,type=FUNCTION[k["action"]],passer=k["shirt"],controlled_receipt=False,
               progressive_receipt=False,actual_target=k["target"])
        if m.get("receipt") is not None:
            receipt=receiver_read(states,contacts,t,m)
            r.update(controlled_receipt=True,progressive_receipt=m["progressive_receipt"],receipt=receipt)
        events.append(r)
    data=dict(seed=d["seed"],source=stamp,events=events,censored=censored)
    save(dest,data)
    return data


def summarize(games):
    counts=Counter()
    splits=defaultdict(Counter)
    for g in games:
        counts.update(censored=g["censored"])
        for e in g["events"]:
            counts.update(passes=1,completed=int(e["controlled_receipt"]),progressive=int(e["progressive_receipt"]))
            if not e["controlled_receipt"]:
                continue
            r=e["receipt"]
            counts.update(released_within_half_second=int(r["quick_release"]))
            if "lost" not in r:
                continue
            moving=r["metres_moved"]>=1
            for k in ("all",r["zone"],"opponent within 3 m" if r["opponent_within_3m"] else "more than 3 m of space"):
                c=splits[k+(" / moved at least 1 m" if moving else " / moved less than 1 m")]
                c.update(receipts=1,lost=int(r["lost"]),shot=int(r["shot"]),progressed_5m=int(r["progress"]))
    return dict(matches=len(games),counts=counts,by_situation=dict(splits))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),metrics=signature(Path(measure.__code__.co_filename)),
        source=signature(TRACES/"design.json"),method="Measure every open-play physical pass by the controlled player "
        "with 5.5 seconds available. Identify the first controlled teammate reception within three seconds, ending "
        "at an intervening restart, goal, opponent possession or another deliberate kick by either side. "
        "Count quick releases separately. Among receivers still in uninterrupted control half a second later, "
        "compare movement under and over one metre and the nearest opponent at that time. Observe opponent control, "
        "a shot and five metres of controlled progress over the next two seconds, stopping at loss or stoppage. "
        "These observed rates do not estimate the causal effect of moving."))
    groups=read(TRACES/"design.json")["fixtures"]
    report={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            paths=[Path(p) for p in groups[group]]
            (OUT/group).mkdir(exist_ok=True)
            remaining=list(paths)
            games=[]
            while remaining:
                ready=[p for p in remaining if trace_path(group,p).exists()]
                if not ready:
                    sleep(5)
                    continue
                games.extend(pool.map(inspect,[(group,p) for p in ready]))
                remaining=[p for p in remaining if p not in ready]
            report[group]=summarize(games)
            save(OUT/"results.json",report)
            print(group,report[group],flush=True)


if __name__=="__main__":
    main()
