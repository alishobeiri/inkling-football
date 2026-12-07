"""Recompute loss attribution after requiring sustained team control and inspect short control spells."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import save
from measure_which_turnovers_cost_the_sprint_player import OUT as LOSSES,zone
from shot_preparation import metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=LOSSES/"secure-possession"


def reattribute(states,minimum):
    previous_side=-1
    streak=0
    last_team=None
    last_own=None
    turnover=None
    visits=Counter()
    first=None
    for t,s in enumerate(states):
        changed=t>0 and s["score"]!=states[t-1]["score"]
        if changed and s["score"][1]:
            first=dict(tick=t,turnover=turnover)
            break
        if changed or s["mode"]!="normal":
            previous_side=-1
            streak=0
            last_team=last_own=turnover=None
            if s["mode"]!="normal":
                continue
        side=s["possession"][0]
        streak=streak+1 if side==previous_side and side>=0 else int(side>=0)
        previous_side=side
        if streak<minimum:
            continue
        if side==0:
            last_own=t
            turnover=None
        elif last_team==0:
            origin=zone(metres(states[last_own]["ball"])[0])
            turnover=dict(last_our_tick=last_own,their_first_tick=t-streak+1,confirmed_tick=t,origin=origin)
            visits[origin]+=1
        last_team=side
    return dict(turnovers=visits,first=first)


def inspect(job):
    group,path=job
    base=LOSSES/group/path.name
    trace=trace_path(group,path)
    dest=OUT/group/path.name
    hashes=[signature(base),signature(trace)]
    if dest.is_file():
        r=read(dest)
        check(r["hashes"]==hashes,"Different observations or original attribution")
        return r
    game=read(base)
    d=load(trace)
    states=d["states"]
    arms={str(k):reattribute(states,k) for k in (1,3,5)}
    first=arms["1"]["first"]
    original=game["first_goal"]
    check(bool(first)==bool(original),"Different first goal")
    check(arms["1"]["turnovers"]==Counter(e["origin"] for e in game["events"]),"One-tick turnover counts differ")
    if first:
        check((first["turnover"]["their_first_tick"] if first["turnover"] is not None else None)==original["direct_loss"],
              "One-tick first goal differs")
    spells=[]
    for e in game["events"]:
        if e["origin_x"]>=0:
            continue
        t=e["last_our_tick"]
        shirt=e["last_our_shirt"]
        s=states[t]
        start=t
        while start>0:
            prev=states[start-1]
            if prev["possession"]!=[0,shirt] or prev["mode"]!="normal" or prev["score"]!=s["score"]:
                break
            start-=1
        gap=min(dist(metres(s["ours"][shirt]),metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        spells.append(dict(tick=t,start=start,shirt=shirt,active=s["active"],ticks=t-start+1,
                           buttons=d["tape"][start:t+1],opponent_gap=gap,first_goal=e["outcome"]=="first goal against"))
    r=dict(seed=d["seed"],hashes=hashes,arms=arms,spells=spells)
    save(dest,r)
    return r


def summarize(games):
    report={}
    for threshold in ("1","3","5"):
        count=Counter()
        causes=Counter()
        for game in games:
            arm=game["arms"][threshold]
            count.update(arm["turnovers"])
            first=arm["first"]
            if first:
                causes[first["turnover"]["origin"] if first["turnover"] else "without a qualifying turnover"]+=1
        report[threshold]=dict(turnovers=count,first_goals=causes)
    spells={}
    for label in ("all own-half losses","own-half losses leading to first goal"):
        cases=[v for g in games for v in g["spells"] if label=="all own-half losses" or v["first_goal"]]
        spells[label]=dict(count=len(cases),one_tick=sum(v["ticks"]==1 for v in cases),
                           at_most_two_ticks=sum(v["ticks"]<=2 for v in cases),at_most_five_ticks=sum(v["ticks"]<=5 for v in cases),
                           opponent_within_1_5m=sum(v["opponent_gap"]<=1.5 for v in cases),
                           controlled_shirt=sum(v["active"]==v["shirt"] for v in cases))
    return dict(matches=len(games),thresholds=report,final_control_spells=spells)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(LOSSES/"design.json"),
        method="Recompute both teams' changes of possession, requiring one, three or five consecutive open-play "
        "observations of the same team to establish control. Loose frames break streaks but keep the team last "
        "established in possession. Restarts and goals clear all history. Record the last confirmed own location "
        "before the opposition wins sustained control. Compare the one-tick reconstruction against the original "
        "loss-by-loss ledger. Also count the length of the last uninterrupted spell for the exact shirt and its "
        "nearest opponent for every own-half loss, including cases that did not concede."))
    report={}
    groups=read(TRACES/"design.json")["fixtures"]
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            remaining=[Path(p) for p in groups[group]]
            games=[]
            while remaining:
                ready=[p for p in remaining if (LOSSES/group/p.name).exists()]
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
