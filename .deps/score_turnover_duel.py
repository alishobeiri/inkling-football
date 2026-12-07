"""Select a fixed response on development fixtures and check it on separate hard games."""
import json
from math import sqrt
from random import Random

from match_store import save
from probe_turnover_duel import ARMS, GROUPS, OUT, HORIZON


def totals(records):
    return dict(
        recoveries=sum(r["regain"] is not None for r in records),
        capped_regain_s=round(sum(r["regain"] if r["regain"] is not None else HORIZON for r in records)/len(records)/10, 3),
        box_ticks=sum(r["box_ticks"] for r in records),
        gf=sum(r["gf"] for r in records), ga=sum(r["ga"] for r in records),
        changed=sum(r["diverged"] for r in records),
        native_press_ticks=sum(r["pressure_ticks"] for r in records))


def score(group):
    files=[OUT/group/f"match-{seed}.json" for seed in GROUPS[group]]
    games=[json.loads(p.read_text()) for p in files]
    records=[r for g in games for r in g["records"]]
    arms={arm:totals([r["outcomes"][arm] for r in records]) for arm in ARMS}
    intervals={}
    for arm in ARMS[1:]:
        pairs=[(len(g["records"]),sum(int(r["outcomes"][arm]["regain"] is not None)-
                  int(r["outcomes"]["usual"]["regain"] is not None) for r in g["records"])) for g in games]
        rng=Random(82984)
        samples=[]
        for _ in range(5000):
            bootstrap=rng.choices(pairs,k=len(pairs))
            n=sum(s for s,_ in bootstrap)
            if n:
                samples.append(100*sum(d for _,d in bootstrap)/n)
        samples.sort()
        intervals[arm]=[round(samples[int(q*len(samples))],1) for q in (.025,.975)]
    return dict(games=len(games),eligible=sum(g["eligible"] for g in games),windows=len(records),arms=arms,
                recovery_delta_percentage_points_match_bootstrap=intervals)


def ranking(r):
    return (r["recoveries"],-r["box_ticks"])


if __name__=="__main__":
    dev=score("development")
    old=dev["arms"]["usual"]
    feasible=[a for a in ARMS[1:] if dev["arms"][a]["ga"]<=old["ga"] and ranking(dev["arms"][a])>ranking(old)]
    selected=max(feasible,key=lambda a:ranking(dev["arms"][a])) if feasible else None
    check=score("confirmation")
    old=check["arms"]["usual"]
    qualifies=bool(selected and check["arms"][selected]["ga"]<=old["ga"] and ranking(check["arms"][selected])>ranking(old))
    result=dict(development=dev,confirmation=check,selected_on_development=selected,confirmed=qualifies)
    save(OUT/"results.json",result)
    print(json.dumps(result,indent=2))
