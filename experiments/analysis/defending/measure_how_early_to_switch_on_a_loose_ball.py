"""Compare switching immediately with waiting for the existing four-observation warning."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_the_upfield_switch import outcome
from finish_ground_outlet_matches import setup
from hard_evals import check, read, signature, verified_game
from match_store import save
from short_pass_projection import UNIT
from switch_when_the_ball_bypasses_the_forward import distances, opening
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT = TRACES.parent/"loose-ball-switch-timing"
WINDOW = 80
CAN_SWITCH = set(UNIT) | {"5","r","R","x"}


def opportunities(states, tape):
    starts = {}
    late = {}
    memory = {}
    available_at = 0
    censored = 0
    for t,key in enumerate(tape):
        s = states[t]
        if s["score"][1]:
            break
        cooling_down = t < memory.get("next",0)
        delayed = opening(memory,t,s,key)
        if delayed and delayed["menu"] and s["possession"][0] < 0:
            late[t] = delayed
        if (t < available_at or cooling_down or memory.get("count") != 1 or
                s["possession"][0] >= 0 or key not in CAN_SWITCH):
            continue
        if t+WINDOW > len(tape):
            censored += 1
            continue
        cue = distances(s)
        check(cue is not None,"Missing first loose-ball opportunity")
        starts[t] = dict(tick=t,active=cue["active"],nearest=cue["shirt"],original=key)
        available_at = t+WINDOW
    for t,e in starts.items():
        delayed = late.get(t+3)
        e["delay"] = 3 if delayed and delayed["active"] == e["active"] else None
    return starts,censored


def inspect(job):
    from football_loop import state
    group,p = job
    trace = trace_path(group,p)
    dest = OUT/group/p.name
    stamp = signature(trace)
    if dest.is_file():
        result = read(dest)
        check(result["trace"]==stamp,"Different sprint fixture")
        return result
    d = load(trace)
    states,tape = d["states"],d["tape"]
    starts,censored = opportunities(states,tape)
    if starts:
        g = verified_game(p.parent,d["seed"])
        check(d["hashes"][0]==signature(p),"Different source match")
        with simulator_slot():
            env,keys,ids = setup(g,p)
            try:
                raw = env.reset()[0]
                for t in range(max(starts)+1):
                    if t in starts:
                        e=starts[t]
                        check(state(raw,g["view"],g["features"])==states[t],"Wrong switch opening")
                        snap=env.get_state()
                        base=tape[t:t+WINDOW]
                        arms={}
                        for label,delay in (("usual",None),("now",0),("wait",e["delay"])):
                            if label=="wait" and delay is None:
                                arms[label]=arms["usual"]
                                continue
                            seq=list(base)
                            if delay is not None:
                                seq[delay]="w"
                            for repeat in range(1 if delay is None else 2):
                                env.set_state(snap)
                                future=[state(env.step(ids[keys[k]])[0][0],g["view"],g["features"]) for k in seq]
                                if delay is None:
                                    check(future==states[t+1:t+WINDOW+1],"Usual continuation diverged")
                                elif repeat:
                                    check(future==previous,"Switch and its effects did not reproduce")
                                previous=future
                            z=outcome(states[t],future)
                            z["shirt_after_switch"]=future[delay]["active"] if delay is not None else None
                            z["nearest_when_switched"]=distances(states[t+delay])["shirt"] if delay is not None else None
                            arms[label]=z
                        e["arms"]=arms
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    result=dict(seed=d["seed"],trace=stamp,censored=censored,events=list(starts.values()))
    save(dest,result)
    return result


def summarize(games):
    events=[e for game in games for e in game["events"]]
    slices={}
    for name,rows in (("all",events),("fourth warning persisted",[e for e in events if e["delay"] is not None]),
                      ("warning disappeared",[e for e in events if e["delay"] is None])):
        arms={}
        for label in ("usual","now","wait"):
            cases=[e["arms"][label] for e in rows]
            counts=Counter()
            for v in cases:
                counts.update(goals_against=v["conceded"],goals_for=v["scored"],regains=v["regain"] is not None,
                              requests=v["shirt_after_switch"] is not None,
                              target_selected=v["shirt_after_switch"] is not None and v["shirt_after_switch"]==v["nearest_when_switched"])
            counts["mean_wait_for_regain_s"]=sum((v["regain"] or WINDOW)/10 for v in cases)/len(cases) if cases else None
            counts["median_next_gap_m"]=median(v["first_gap"] for v in cases) if cases else None
            arms[label]=counts
        slices[name]=dict(situations=len(rows),arms=arms)
    a,b=slices["all"]["arms"]["wait"],slices["all"]["arms"]["now"]
    passed=bool(events and b["goals_against"]<=a["goals_against"] and b["goals_for"]>=a["goals_for"]
                and b["regains"]>=a["regains"] and (b["goals_against"]<a["goals_against"] or b["regains"]>a["regains"]))
    return dict(matches=len(games),matches_with_opportunities=sum(bool(g["events"]) for g in games),
                censored=sum(g["censored"] for g in games),slices=slices,passed=passed)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),trigger=signature(Path(opening.__code__.co_filename)),
        method="At the first observation of the stranded-forward geometry, include every eligible loose ball "
        "with a switch-compatible button and no existing cooldown. Compare the usual sprint inputs, one native "
        "switch now, and one switch if the original fourth-observation warning fires three ticks later for the "
        "same shirt. Keep short-lived warnings. Start at most one comparison per eight seconds. Verify every "
        "original state and reproduce the changed branches twice. Measure the actual new shirt, secure regains, "
        "goals for and against. Wait time is capped at eight seconds when the team fails to regain. These branches "
        "replay subsequent original inputs. Require more regains or fewer concessions without worsening the other "
        "measure or goals for on both cohorts before testing an earlier live prompt."))
    groups=read(TRACES/"design.json")["fixtures"]
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            games=list(pool.map(inspect,[(group,Path(p)) for p in paths]))
        r=summarize(games)
        save(OUT/(group+"-result.json"),r)
        print(group,r["slices"]["all"],r["passed"],flush=True)


if __name__=="__main__":
    main()
