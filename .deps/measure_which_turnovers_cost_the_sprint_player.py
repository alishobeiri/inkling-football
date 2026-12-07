"""Follow each live change of possession until we touch the ball again, a restart, or the first goal against."""
from bisect import bisect_left
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

from attribute_native_offside_touches import FUNCTION
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import save
from shot_preparation import M,metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"turnovers-before-the-first-goal"


def zone(x):
    if x < -M/3:
        return "defensive third"
    return "own middle third" if x<0 else "attacking half"


def inspect_match(d):
    states=d["states"]
    kicks=[e for e in d["touches"] if e["kind"]==0 and e["action"] in (4,5,6,7,8)]
    kick_ticks=[e["tick"] for e in kicks]
    shots=[e["tick"] for e in kicks if e["team"]==1 and e["action"]==8]
    own=None
    loss=None
    events=[]
    first=None
    exposure=Counter()
    def close_loss(t,outcome):
        nonlocal loss
        if loss is not None:
            at=loss["tick"]
            shot=bisect_left(shots,at)
            loss.update(end=t,outcome=outcome,shot=shot<len(shots) and shots[shot]<t)
            events.append(loss)
            loss=None
    for t,s in enumerate(states):
        if t and s["score"]!=states[t-1]["score"]:
            if s["score"][1]:
                first=dict(tick=t,direct_loss=loss["tick"] if loss is not None else None,
                           leading=states[t-1]["score"][0]>0)
                close_loss(t,"first goal against")
                break
            close_loss(t,"our goal")
            own=None
        if s["mode"]!="normal":
            close_loss(t,"stoppage")
            own=None
            continue
        if t<len(states)-1:
            exposure["leading" if s["score"][0] else "tied"]+=1
        side,shirt=s["possession"]
        if side==0:
            close_loss(t,"our control")
            own=(t,shirt)
        elif side==1 and own is not None:
            start,old=own
            last=next((e for e in reversed(kicks[bisect_left(kick_ticks,start):bisect_left(kick_ticks,t)])
                       if e["team"]==0 and e["shirt"]==old),None)
            origin=metres(states[start]["ball"])[0]
            at_loss=metres(s["ball"])[0]
            loss=dict(tick=t,last_our_tick=start,last_our_shirt=old,their_shirt=shirt,
                      origin_x=origin,loss_x=at_loss,origin=zone(origin),where=zone(at_loss),
                      release=FUNCTION[last["action"]] if last else "no deliberate kick in loss interval")
            own=None
    close_loss(len(states)-1,"full time")
    check(sum(e["outcome"]=="first goal against" for e in events)==int(bool(first and first["direct_loss"] is not None)),
          "First goal attributed to multiple turnovers")
    return dict(seed=d["seed"],first_goal=first,events=events,exposure=exposure)


def inspect(job):
    group,path=job
    source=trace_path(group,path)
    stamp=signature(source)
    dest=OUT/group/path.name
    if dest.exists():
        r=read(dest)
        check(r["source"]==stamp,"Different loss trajectory")
        return r
    r=dict(source=stamp,**inspect_match(load(source)))
    save(dest,r)
    return r


def summarize(games):
    counts=defaultdict(Counter)
    time=defaultdict(Counter)
    firsts=direct=0
    for g in games:
        first=g["first_goal"]
        for phase,n in g["exposure"].items():
            time[phase]["normal_ticks"]+=n
        if first:
            firsts+=1
            direct+=first["direct_loss"] is not None
            time["leading" if first["leading"] else "tied"]["first_goals"]+=1
        for e in g["events"]:
            for k in ("all","last own control / "+e["origin"],"first opponent control / "+e["where"],"kick / "+e["release"]):
                counts[k].update(turnovers=1,led_to_shot=int(e["shot"]),
                                 led_to_first_goal=int(e["outcome"]=="first goal against"))
    return dict(matches=len(games),first_goals=firsts,attributed_to_direct_turnovers=direct,
                other_first_goals=firsts-direct,exposure=time,groups=counts)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(TRACES/"design.json"),
        method="After one or more consecutive own controlled observations, allow loose-ball flight until the "
        "first controlled opposition touch in the same open play. Track the opposition until our next control, "
        "either goal, a stoppage or full time. Record every native opposition shot in that attack as a binary "
        "shot outcome. Group by the location of our last control and their first control separately. End each "
        "match at its first concession. A control lasting one tick ends an attack. Restart attacks and direct own "
        "goals with no opponent control are outside the direct-turnover denominator."))
    report={}
    with ProcessPoolExecutor(2) as pool:
        for group,files in [(g,read(TRACES/"design.json")["fixtures"][g]) for g in ("public","archived")]:
            paths=[Path(p) for p in files]
            (OUT/group).mkdir(exist_ok=True)
            games=[]
            while paths:
                ready=[p for p in paths if trace_path(group,p).exists()]
                if not ready:
                    sleep(5)
                    continue
                games.extend(pool.map(inspect,[(group,p) for p in ready]))
                paths=[p for p in paths if p not in ready]
            report[group]=summarize(games)
            save(OUT/"results.json",report)
            print(group,report[group],flush=True)


if __name__=="__main__":
    main()
