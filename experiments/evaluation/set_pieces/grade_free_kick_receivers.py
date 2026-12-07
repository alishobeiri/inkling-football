"""Follow actual free-kick deliveries through first control and the next twelve seconds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from shot_preparation import metres
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT = TRACES.parent / "free-kick-receivers"
WINDOW = 120


def delivery(states, touches, kick, end):
    """The first state after a native touch is the observation at tick + 1."""
    t, team, taker = kick["tick"], kick["team"], kick["shirt"]
    initial = states[t]
    receiver = kick["target"]
    label = "ours" if team == 0 else "theirs"
    other = "theirs" if team == 0 else "ours"
    gap = None
    if receiver is not None:
        point = metres(initial[label][receiver])
        gap = min(dist(point, metres(p)) for p, on in zip(initial[other], initial[other+"_active"]) if on)
    first = None
    lost = secured = interrupted = False
    run = 0
    live = False
    before_restart_against = before_restart_for = False
    for s in states[t+1:end+1]:
        if s["score"] != initial["score"]:
            before_restart_against = s["score"][1] > initial["score"][1]
            before_restart_for = s["score"][0] > initial["score"][0]
            break
        if s["mode"] == "free_kick" and not live:
            continue
        if s["mode"] != "normal":
            interrupted = True
            break
        live = True
        side, shirt = s["possession"]
        if first is None and side >= 0 and (side, shirt) != (team, taker):
            first = [side, shirt]
        if side == 1-team:
            lost = True
        if not lost:
            run = run+1 if side == team and shirt != taker else 0
            secured |= run >= 5
    later = next((e for e in touches if (e["tick"],e["ms"]) > (t,kick["ms"]) and e["tick"] < end), None)
    return dict(tick=t, team=team, taker=taker, action=kick["action"], target=receiver,
                field_x=metres(initial["ball"])[0], target_gap_m=gap, first_control=first,
                first_physical_touch=later, secured=secured, lost_before_secured=lost and not secured,
                reset_before_horizon=interrupted, conceded_before_restart=before_restart_against,
                scored_before_restart=before_restart_for, conceded=states[end]["score"][1]-initial["score"][1],
                scored=states[end]["score"][0]-initial["score"][0])


def restarts(d):
    states, tape, touches = d["states"], d["tape"], d["touches"]
    stop = next((i for i,s in enumerate(states) if s["score"][1]), len(tape))
    found = []
    missing = censored = 0
    for mode, segment in groupby(range(stop), key=lambda i: states[i]["mode"]):
        if mode != "free_kick":
            continue
        ticks = list(segment)
        kicks = [e for e in touches if ticks[0] <= e["tick"] <= ticks[-1]
                 and e["kind"] == 0 and e["action"] in DELIBERATE]
        if not kicks:
            missing += 1
            continue
        kick = kicks[0]
        t = kick["tick"]
        if t+WINDOW > len(tape):
            censored += 1
            continue
        found.append(dict(start=ticks[0], requested=tape[ticks[0]],
                          **delivery(states,touches,kick,t+WINDOW)))
    return dict(seed=d["seed"], events=found, missing=missing, censored=censored)


def classify(e):
    if e["team"]:
        return "their kick"
    if e["field_x"] >= 0:
        return "our kick in their half"
    if e["action"] == 6 and e["target"] == 6:
        return "our own-half lob to #6"
    if e["action"] == 6:
        return "our own-half lob to another shirt"
    return "our other own-half kick"


def inspect(job):
    group,path = job
    source = trace_path(group,path)
    dest = OUT/group/path.name
    stamp = signature(source)
    if dest.exists():
        result = read(dest)
        check(result["source"] == stamp, "Free-kick trajectory changed")
        return result
    result = dict(source=stamp, **restarts(load(source)))
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)), source=signature(TRACES/"design.json"),
        method="All free kicks taken while the clean sheet lasts. Identify the taker and target at actual "
        "native kick contact. Follow twelve seconds, report incomplete windows and unlinked restarts. "
        "Secure means five consecutive ticks of other-player control by the kicking side before opponent "
        "control or a restart. Goals before the next stoppage and all goals within twelve seconds are separate."))
    groups = read(TRACES/"design.json")["fixtures"]
    summary = {}
    for group, paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            games = list(pool.map(inspect,[(group,Path(p)) for p in paths]))
        counts = {}
        for game in games:
            for e in game["events"]:
                counts.setdefault(classify(e),Counter()).update(
                    deliveries=1, secured=int(e["secured"]), lost_early=int(e["lost_before_secured"]),
                    conceded_before_restart=int(e["conceded_before_restart"]), scored=e["scored"], conceded=e["conceded"])
        summary[group] = dict(matches=len(games), unlinked=sum(g["missing"] for g in games),
                              censored=sum(g["censored"] for g in games), counts=counts)
        print(group,summary[group],flush=True)
    save(OUT/"results.json",summary)


if __name__ == "__main__":
    main()
