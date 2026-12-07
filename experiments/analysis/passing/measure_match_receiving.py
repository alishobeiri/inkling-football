"""Count risky receptions and their next two seconds in each complete paired game."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import json
import sys
import time

from map_value_after_receiving import collect
from match_store import load_match,save
from shot_preparation import metres
from test_receivers_in_motion import OUT as BASE


def audit(job):
    d,mode,seed=job
    p=d/mode/f"match-{seed}.json"
    dest=d/"reception-checks"/mode
    dest.mkdir(parents=True,exist_ok=True)
    contacts=collect(p,dest)
    g=load_match(p)
    rows=g["decisions"]
    stats=Counter()
    for rec in contacts["receipts"]:
        t,n=rec["tick"],rec["shirt"]
        s=rows[t]["state"]
        if n==0 or s["active"]!=n:
            continue
        p0=metres(s["ours"][n])
        gap=min(dist(p0,metres(z)) for z,on in zip(s["theirs"],s["theirs_active"]) if on)
        if gap>3:
            continue
        stats["receptions"]+=1
        spell=[s]
        for r in rows[t+1:t+6]:
            q=r["state"]
            if q["mode"]!="normal" or q["score"]!=s["score"] or q["possession"]!=[0,n]:
                break
            spell.append(q)
        if len(spell)==6:
            stats["still_controlled_at_half_second"]+=1
            travel=sum(dist(metres(x["ours"][n]),metres(y["ours"][n])) for x,y in zip(spell,spell[1:]))
            stats["travel_under_one_metre"]+=travel<1
        for r in rows[t+1:t+21]:
            q=r["state"]
            if q["mode"]!="normal" or q["score"]!=s["score"]:
                break
            side,who=q["possession"]
            if side>=0 and (side!=0 or who!=n):
                stats["opponent_first" if side==1 else "teammate_first"]+=1
                break
    return mode,stats


def main(root):
    design=json.loads((root/"design.json").read_text())
    seeds=design["seeds"]["development"]
    d=root/"development"
    modes=("usual","coach","neutral") if root.name=="closing-pressure" else ("usual","turn","continue")
    jobs={(m,k) for m in modes for k in seeds}
    totals={m:Counter() for m in modes}
    active=set()
    with ProcessPoolExecutor(max_workers=2) as pool:
        while jobs or active:
            for m,k in sorted(jobs):
                if len(active)>=2:
                    break
                if (d/m/f"match-{k}.json").is_file():
                    jobs.remove((m,k))
                    active.add(pool.submit(audit,(d,m,k)))
            for f in list(active):
                if f.done():
                    mode,c=f.result()
                    totals[mode].update(c)
                    active.remove(f)
            if jobs or active:
                time.sleep(1)
    save(root/"development-receiving.json",dict(games_per_arm=len(seeds),tallies=totals,
        method="Use native-verified open-play passes, with an outfielder controlling a teammate's pass within four "
        "seconds and at least 30 simulator seconds remaining. At receipt the model must control the receiver and "
        "a rival must be within 3 m. Identify which other player gains possession first within two seconds before "
        "a restart or score change. For balls held continuously for half a second, measure actual distance travelled."))
    print(root.name,totals,flush=True)


if __name__=="__main__":
    main(BASE/"closing-pressure" if sys.argv[1:] == ["closing"] else BASE)
