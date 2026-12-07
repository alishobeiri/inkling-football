"""Measure false alarms and missed first goals for the early pressure cue on whole trajectories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from close_an_unopposed_central_run import opening
from compare_clean_defenses import frozen_json
from evaluate_pressure_before_shooting_range import OUT as PARENT,WINDOW
from hard_evals import check,read,signature
from locate_first_goals_against_the_sprint_player import OUT as SHOTS
from match_store import save
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=PARENT/"warning-coverage"


def assess(d,first):
    states,tape=d["states"],d["tape"]
    goal=first["tick"] if first else None
    stop=goal if goal is not None else len(tape)
    shots=[e for e in d["touches"] if e["team"]==1 and e["action"]==8 and e["kind"]==0]
    warnings=[]
    memory={}
    for t in range(1,stop):
        event=opening(memory,t,states[t-1],states[t],tape[t])
        if not event:
            continue
        horizon=min(t+WINDOW,len(tape))
        end=next((i for i in range(t+1,horizon+1) if states[i]["score"]!=states[t]["score"] or
                  states[i]["mode"]!="normal" or states[i]["possession"][0]==0),horizon)
        physical=[e for e in shots if t<=e["tick"]<end]
        linked=(goal is not None and t<goal<=horizon and end==goal and
                first["last_kick"] in physical)
        warnings.append(dict(tick=t,end=end,shot=bool(physical),concession=linked,
            censored=horizon<t+WINDOW and end==horizon and states[end]["mode"]=="normal"
                     and states[end]["score"]==states[t]["score"] and states[end]["possession"][0]!=0))
    linked_shots=[w for w in warnings if w["concession"]]
    return dict(seed=d["seed"],first_goal=goal,first_scoring_shot=bool(first and first["last_kick"] and
              first["last_kick"]["team"]==1 and first["last_kick"]["action"]==8),
              earliest_warning_seconds=(goal-min(w["tick"] for w in linked_shots))/10 if linked_shots else None,
              warnings=warnings)


def inspect(job):
    group,path=job
    trace=trace_path(group,path)
    goals=SHOTS/group/path.name
    dest=OUT/group/path.name
    hashes=[signature(trace),signature(goals)]
    if dest.exists():
        r=read(dest)
        check(r["sources"]==hashes,"Warning coverage source changed")
        return r
    r=dict(sources=hashes,**assess(load(trace),read(goals)["first_goal"]))
    save(dest,r)
    return r


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),pressure=signature(PARENT/"design.json"),
        shots=signature(SHOTS/"design.json"),method="Examine every trigger on the unchanged sprint player. A "
        "warning covers a scoring shot only when the physical scoring kick is after the cue on the same attack, "
        "before our team next controls the ball or play stops, and the goal arrives within six seconds. Count "
        "each first goal once for coverage, and each warning separately for precision. Count incomplete warnings."))
    totals={}
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            games=list(pool.map(inspect,[(group,Path(p)) for p in paths]))
        c=Counter()
        for g in games:
            c.update(matches=1, first_goals=int(g["first_goal"] is not None),scoring_shots=int(g["first_scoring_shot"]),
                     goals_warned=int(g["earliest_warning_seconds"] is not None))
            for w in g["warnings"]:
                c.update(warnings=1,censored=int(w["censored"]),warnings_with_shot=int(w["shot"]),
                         warnings_with_goal=int(w["concession"]))
        totals[group]=dict(c)
        print(group,totals[group],flush=True)
    save(OUT/"results.json",totals)


if __name__=="__main__":
    main()
