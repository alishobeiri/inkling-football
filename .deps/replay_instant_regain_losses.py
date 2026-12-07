"""Test when a single native button could preserve an own-half regain lost on the very next tick."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save


PARENT = TRIALS/"defender-trailing-ball-v1/regain-sequences/current"
OUT = PARENT/"next-tick-loss"
OFFSETS = (-4,-2,0)


def timing(job):
    from football_loop import state
    group,m,ticks = job
    path = Path(m["trace"])
    dest = OUT/group/path.name
    stamp = dict(match=m["trace_sha256"], evaluator=signature(Path(__file__)))
    check(stamp["match"] == signature(path),"Different original match")
    if dest.exists():
        old = read(dest)
        check(old["stamp"]==stamp and old["ticks"]==ticks,"Different replay inputs")
        return old["records"]
    g = verified_game(path.parent,m["seed"])
    rows = g["decisions"]
    fs = g["features"]
    forks = {}
    for at in ticks:
        check(rows[at]["state"]["possession"][0]==0 and rows[at+1]["state"]["possession"][0]==1,
              "Expected loss one tick after recovery")
        if at >= 4 and all(rows[j]["state"]["mode"]=="normal" and rows[j]["state"]["score"]==[0,0]
                           for j in range(at-4,at+1)):
            for offset in OFFSETS:
                forks.setdefault(at+offset,[]).append(at)
    records = []
    if forks:
        with simulator_slot():
            env,keys,ids = setup(g,path)
            try:
                raw = env.reset()[0]
                for t,r in enumerate(rows[:max(forks)+1]):
                    if t in forks:
                        check(state(raw,12,fs)==r["state"],"Different state before input")
                        snap = env.get_state()
                        for at in forks[t]:
                            arms = {}
                            for key in keys:
                                repeats = []
                                for _ in range(2):
                                    env.set_state(snap)
                                    observations = []
                                    for j in range(t,at+3):
                                        action = keys[key] if j==t else rows[j]["action"]
                                        z = state(env.step(ids[action])[0][0],12,fs)
                                        if key==r["reply"]:
                                            check(z==rows[j+1]["state"],"Original inputs failed to reproduce match")
                                        if j+1 >= at:
                                            observations.append(z)
                                    repeats.append(observations)
                                check(repeats[0]==repeats[1],"Native fork changed on repetition")
                                # At offset zero the initial regain is common to every alternative.
                                trace = ([r["state"]]+repeats[0]) if t==at else repeats[0]
                                check(len(trace)==4,"Incomplete observations around regain")
                                owners = [z["possession"][0] if z["mode"]=="normal" and z["score"]==[0,0]
                                          else None for z in trace]
                                arms[key] = owners
                            records.append(dict(seed=m["seed"],regain=at,offset=t-at,original=r["reply"],arms=arms))
                        env.set_state(snap)
                    raw = env.step(ids[r["action"]])[0][0]
            finally:
                env.close()
    save(dest,dict(stamp=stamp,ticks=ticks,records=records))
    return records


def summarize(rows):
    result = {}
    for offset in OFFSETS:
        counts = Counter()
        for r in rows:
            if r["offset"] != offset:
                continue
            traces = r["arms"].values()
            check(r["arms"][r["original"]][:2]==[0,1],"Baseline disagrees with next-tick loss")
            counts.update(cases=1, buttons_tested=len(r["arms"]),
                          any_retained_next_tick=any(s[:2]==[0,0] for s in traces),
                          any_retained_through_03s=any(s==[0,0,0,0] for s in traces))
        result[str(offset)] = counts
    return result


def main():
    OUT.mkdir(exist_ok=True)
    design = dict(offsets=list(OFFSETS), method="For every verified, scoreless, own-half regain actually lost "
        "on the next observation, test each enabled native button at the regain or 0.2 or 0.4 s earlier. "
        "Require open play over the preceding four ticks in all arms at selection. Change one input, then "
        "use the original timed inputs through 0.3 s after the original regain. Replay each fork twice. "
        "Count only our team holding the ball at the original regain and the next tick, or continuously "
        "through all four observations. These retrospective best-available actions diagnose timing.")
    frozen_json(OUT/"design.json",design)
    report = {}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            matches = read(PARENT/(group+".json"))
            jobs = [(group,m,[e["tick"] for e in m["regains"] if e["phase"]=="scoreless" and e["lost"]==e["tick"]+1])
                    for m in matches]
            jobs = [j for j in jobs if j[2]]
            rows = [r for records in pool.map(timing,jobs) for r in records]
            report[group] = dict(selected_losses=sum(len(ticks) for _,_,ticks in jobs), by_offset=summarize(rows))
            save(OUT/"results.json",report)
            print(group,report[group],flush=True)


if __name__=="__main__":
    main()
