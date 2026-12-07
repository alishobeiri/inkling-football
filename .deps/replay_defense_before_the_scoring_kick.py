"""Test which native inputs could change the first conceded goal at several times before the shot."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from phase_controls import options, keys_for
from short_pass_projection import UNIT


STUDY=TRIALS/"protect-clean-lead-v1"
SOURCE=STUDY/"conceded-goal-review/first-concession-kicks.json"
OUT=STUDY/"prevent-the-first-goal"
OFFSETS=(-12,-8,-4,0)


def replay(record):
    from football_loop import state
    seed=record["seed"]
    path=next(STUDY.glob(f"screen-*/challenger/match-{seed}.json"))
    g=verified_game(path.parent,seed)
    goal=record["goal_tick"]
    shot=record["last_kick"]["tick"]
    rows=g["decisions"]
    stop=min(len(rows),goal+20)
    available=keys_for(*options(g["features"]))
    fs=dict(g["features"],pressure=True)
    timings={str(k):shot+k for k in OFFSETS if shot+k>=0 and rows[shot+k]["state"]["score"]==rows[shot]["state"]["score"]}
    if "pass_to_shooter" in record:
        timings["receipt"]=record["pass_to_shooter"]["received"]
    stamp=dict(trace=signature(path),source=signature(SOURCE),script=signature(Path(__file__)))
    dest=OUT/path.name
    if dest.is_file():
        saved=read(dest)
        check(saved["stamp"]==stamp,"Different goal replay")
        return saved
    forks={}
    with simulator_slot():
        env,keys,ids=setup(dict(g,features=fs),path)
        try:
            raw=env.reset()[0]
            for t in range(stop):
                opening=rows[t]["state"]
                if t in timings.values():
                    check(state(raw,12,fs)==opening,"Extra native controls changed the baseline position")
                    snap=env.get_state()
                    arms={}
                    for key in (*available,"c","b","c-pulse","b-pulse"):
                        trace=[]
                        for _ in range(2):
                            env.set_state(snap)
                            result=[]
                            for j in range(t,stop):
                                button=rows[j]["reply"]
                                if j==t:
                                    button=key[0] if key.endswith("-pulse") else key
                                elif j==t+4 and key.endswith("-pulse"):
                                    button=key[0].upper()
                                native=env.step(ids[keys[button]])[0][0]
                                z=state(native,12,fs)
                                if key==rows[t]["reply"]:
                                    expected=rows[j+1]["state"] if j+1<len(rows) else g["final_state"]
                                    check(z==expected,"Unchanged input lost the original goal")
                                result.append(z)
                            trace.append(result)
                        check(trace[0]==trace[1],"Native goal fork failed to repeat")
                        after=trace[0]
                        first=next((t+i+1 for i,z in enumerate(after) if z["score"][1]>opening["score"][1]),None)
                        end=after[-1]
                        arms[key]=dict(conceded=first,score=end["score"],end=state_hash(end))
                    check(arms[rows[t]["reply"]]["conceded"]==goal,"Different original concession")
                    forks[str(t)]=dict(usual=rows[t]["reply"],arms=arms,active=opening["active"],
                                       possession=opening["possession"],ball=opening["ball"])
                    env.set_state(snap)
                raw=env.step(ids[rows[t]["action"]])[0][0]
            check(state(raw,12,fs)==(rows[stop]["state"] if stop<len(rows) else g["final_state"]),
                  "Restoring the alternatives changed the match")
        finally:
            env.close()
    result=dict(seed=seed,stamp=stamp,goal=goal,end=stop,shooter=record["last_kick"]["shirt"],
                team=record["last_kick"]["team"],timings=timings,forks=forks)
    save(dest,result)
    return result


def summarize(records):
    result={}
    for name in (*map(str,OFFSETS),"receipt"):
        c=Counter()
        for r in records:
            if name not in r["timings"]:
                continue
            a=r["forks"][str(r["timings"][name])]["arms"]
            saved={k for k,v in a.items() if v["conceded"] is None}
            c.update(cases=1,any_control=bool(saved),any_direction=bool(saved & UNIT.keys()),
                     switch="w" in saved,slide="t" in saved,pressure="c" in saved,team_pressure="b" in saved,
                     pressure_pulse="c-pulse" in saved,team_pulse="b-pulse" in saved)
        result[name]=c
    return result


def main():
    OUT.mkdir(exist_ok=True)
    all_cases=read(SOURCE)["records"]
    cases=[r for r in all_cases if r["last_kick"] and r["last_kick"]["team"]==1 and r["last_kick"]["action"]=="shot"]
    frozen_json(OUT/"design.json",dict(fixtures=[r["seed"] for r in cases],source=signature(SOURCE),
        evaluator=signature(Path(__file__)),method="Replay each opposing shot that ended a public clean sheet. "
        "Add native pressure and teammate pressure to the ordinary 20-button controls; verify identical baseline "
        "observations. Replace one button 1.2, 0.8 or 0.4 s before physical contact, at contact, and at physical "
        "receptions verified for direct passes to the shooter. Also test pressing with an explicit release four "
        "ticks later. Replay all other recorded inputs until two seconds after the original goal or full time. "
        "Require matching native trajectories twice. Count a save only if no goal against occurs by that deadline."))
    with ProcessPoolExecutor(2) as pool:
        records=list(pool.map(replay,cases))
    counts=summarize(records)
    save(OUT/"results.json",dict(opponent_shots=len(records),first_concessions=len(all_cases),outcomes=counts))
    print(counts,flush=True)


if __name__=="__main__":
    main()
