"""Check when the defensive prompt appears relative to the actual ball carrier crossing our box line."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from defend_the_ball_carrier_at_the_box import inside, opening
from hard_evals import check, read, signature, verified_game
from match_store import save
from shot_preparation import metres
from trace_first_control_in_our_box import FIXTURES, OUT


def inspect(item):
    path,reference=item
    g=verified_game(path.parent,reference["seed"])
    states=[r["state"] for r in g["decisions"]]+[g["final_state"]]
    memory={}
    offers=[]
    for t,s in enumerate(states[:-1]):
        if s["score"][1]:
            break
        if not opening(memory,t,s):
            continue
        if t+6>=len(states):
            offers.append(dict(tick=t,shirt=s["possession"][1],arrival=None,censored=True))
            continue
        owner=s["possession"]
        arrival=None
        for j in range(t,t+7):
            z=states[j]
            if z["mode"]!="normal" or z["score"]!=s["score"] or (z["possession"][0]>=0 and z["possession"]!=owner):
                break
            if z["possession"]==owner and inside(metres(z["ball"])):
                arrival=j
                break
        offers.append(dict(tick=t,shirt=owner[1],arrival=arrival,censored=False))
    goals=[]
    for e in reference["entries"]:
        if e["kind"]!="carry across line" or e["goal"] is None:
            continue
        matching=[v for v in offers if e["chain_start"]<=v["tick"]<=e["tick"] and v["shirt"]==e["shirt"]]
        goals.append(dict(entry=e["tick"],goal=e["goal"],shirt=e["shirt"],
                          warning=matching[-1]["tick"] if matching else None))
    return dict(seed=g["seed"],trace_sha256=signature(path),offers=offers,goals=goals)


def main():
    reference=read(OUT/"results.json")
    check(reference["source"]==signature(FIXTURES),"Different census")
    sources={int(Path(p).stem[6:]):Path(p) for p in read(FIXTURES)["fixtures"]}
    with ProcessPoolExecutor(3) as pool:
        games=list(pool.map(inspect,[(sources[g["seed"]],g) for g in reference["games"]]))
    offers=[v for g in games for v in g["offers"] if not v["censored"]]
    goals=[v for g in games for v in g["goals"]]
    warned=[e for e in goals if e["warning"] is not None]
    stats=dict(matches=len(games),offers=len(offers),censored=sum(v["censored"] for g in games for v in g["offers"]),
               confirmed_carry_by_06s=sum(v["arrival"] is not None for v in offers),
               warned_before_crossing=sum(v["arrival"] is not None and v["tick"]<v["arrival"] for v in offers),
               carry_entry_concessions=len(goals),warned_before_or_at_entry=len(warned),
               median_seconds_before_goal=median((e["goal"]-e["warning"])/10 for e in warned) if warned else None)
    save(OUT/"alert-coverage.json",dict(source=signature(FIXTURES),cue=signature(Path(opening.__code__.co_filename)),
                                        stats=stats,games=games))
    print(stats,flush=True)


if __name__=="__main__":
    main()
