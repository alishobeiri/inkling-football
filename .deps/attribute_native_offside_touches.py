"""Recover the last two real native touches on each offside, including loose-ball touches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sys

from build_referee_touch_observer import OUT as LIB
from compare_leading_offsides import OUT as PARENT
from match_store import load_match, save
from onside_passing import margin
from phase_controls import native_controls, options
from trace_referee_position import runner

OUT = PARENT / "native-touch-attribution"
FUNCTION = ("none","movement","control","trap","short pass","long pass","high pass","header",
            "shot","deflect","catch","interfere","trip","sliding","special")
TOUCH = ("kicked","nonkicked","accidental","none")


def fixtures():
    groups = [(PARENT / stage, "score") for stage in ("development", "confirmation")]
    groups.append((PARENT / "follow-original-short-receiver/full-matches/development", "usual"))
    for root, arm in groups:
        for path in sorted((root / "medium" / arm).glob("match-*.json")):
            yield path, root / "referee" / ("medium-" + arm + "-" + path.name)


def replay_touches(path,g,checks,with_targets):
    seed=g["seed"]
    lib = LIB.with_name("referee-pass-observer") if with_targets else LIB
    sys.path.insert(0, str(lib))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve() == lib / "_gameplayfootball.so"
    from football_loop import football, state
    from evaluate_inkling import simulator_slot
    api = ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes = [ctypes.c_char_p]
    api.football_audit_step.argtypes = [ctypes.c_int]
    api.football_audit_step.restype = None
    fs, rows = g["features"], g["decisions"]
    scenario = json.loads((path.parent / "settings.json").read_text())["scenario"]
    actions, ids, _ = native_controls(*options(fs))
    with TemporaryDirectory() as folder, simulator_slot():
        trace = Path(folder) / "touches"
        assert api.football_audit_open(bytes(trace)) == 0
        env = football.create_environment(env_name=scenario, representation="raw", other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":actions,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw = env.reset()[0]
            for i, row in enumerate(rows):
                if i % 100 == 0 or i in checks or i-1 in checks:
                    assert state(raw, g["view"], fs) == row["state"], (seed, i)
                api.football_audit_step(i)
                raw = env.step(ids[row["action"]])[0][0]
            assert state(raw, g["view"], fs) == g["final_state"]
        finally:
            env.close()
            api.football_audit_open(None)
        return trace.read_text().splitlines()


def observe(args):
    path, ref, with_targets = args
    seed = int(path.stem[6:])
    output = OUT / "pass-targets" if with_targets else OUT
    dest = output / f"match-{seed}.json"
    if dest.is_file():
        return json.loads(dest.read_text())
    g = load_match(path)
    rows = g["decisions"]
    calls = {e["decision"]: e["awarded_to"] for e in json.loads(ref.read_text())["offsides"]}
    lines = replay_touches(path,g,calls,with_targets)
    last = source = None
    whistles = {}
    flag_checks = set()
    touches = Counter()
    kicks = {}
    for line in lines:
        event, *fields = line.split()
        if event == "P":
            step,time,team,shirt,function,original,refined,chosen = map(int,fields[:8])
            kicks[time,team,shirt] = dict(tick=step,ms=time,team=team,passer=shirt,action=FUNCTION[function],
                initial_target=original,refined_target=refined,release_target=chosen,
                angle_change=float(fields[8]),animation_frame=int(fields[9]))
            continue
        step, time, team, shirt, function, touch = map(int, fields)
        current = dict(tick=step, ms=time, team=team, shirt=shirt, action=FUNCTION[function], touch=TOUCH[touch])
        if event == "T":
            source, last = last, current
            if source:
                prior = kicks.get((source["ms"],source["team"],source["shirt"]))
                if prior and "next_contact" not in prior:
                    prior["next_contact"]=current
            if team == 0 and 0 <= step < len(rows) and rows[step]["state"]["mode"] == "normal":
                touches[current["action"]]+=1
            continue
        assert last == current and source and source["team"] == team
        if event == "A":
            flag_checks.add(step)
            continue
        assert event == "W"
        assert step not in calls or calls[step] is None or calls[step] == 1-team
        if team == 0:
            candidate = runner(rows, step)
            if candidate is not None:
                assert candidate[0] == shirt, (seed,step,shirt,candidate)
        s = rows[source["tick"]]["state"]
        whistles[step] = dict(source=source,offender=current,ms_between=time-source["ms"],
                              prior_button=rows[source["tick"]]["reply"],
                              offside_margin_observed_m=round(margin(s,shirt),2) if team==0 else None)
        if with_targets and source["action"] in ("short pass","long pass","high pass") and source["touch"]=="kicked":
            kick=kicks.get((source["ms"],source["team"],source["shirt"]))
            if kick:
                assert kick["next_contact"]==current
                kick["whistled"]=True
                whistles[step]["pass_targets"]=[kick[k] for k in ("initial_target","refined_target","release_target")]
    foul_overrides=sorted(calls.keys()-whistles.keys())
    assert all(i in flag_checks for i in foul_overrides), (seed,foul_overrides,flag_checks)
    data = dict(seed=seed,score=g["score"],open_play_attacking_touches=touches,events=list(whistles.values()))
    data["earlier_foul_enforced"]=[dict(tick=i,restart_awarded_to=calls[i]) for i in foul_overrides]
    data["direct_whistles_missing_from_restart_comparison"]=sorted(whistles.keys()-calls.keys())
    if with_targets:
        data["passes"]=[r for r in kicks.values() if r["team"]==0 and rows[r["tick"]]["state"]["mode"]=="normal"]
    save(dest,data)
    return data


def main():
    OUT.mkdir(exist_ok=True)
    targets = "--passes" in sys.argv[1:]
    output = OUT / "pass-targets" if targets else OUT
    output.mkdir(exist_ok=True)
    tasks = [(*pair,targets) for pair in fixtures()]
    seeds = [s for s in sys.argv[1:] if s.isdigit()]
    if seeds:
        tasks = [t for t in tasks if t[0].stem == "match-"+seeds[0]]
        assert len(tasks)==1
        result=observe(tasks[0])
        print(result["seed"],result["events"],len(result.get("passes",[])),flush=True)
        return
    assert len(tasks) == len({p.name for p,_,_ in tasks}) == 60
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(observe,tasks))
    cases=[e for g in results for e in g["events"] if e["offender"]["team"]==0]
    counts=Counter(e["source"]["action"] for e in cases)
    types=Counter(e["source"]["touch"] for e in cases)
    summary=dict(matches=len(results),verified_all_native_calls=True,
         datasets=[str(p.parent) for p,_,_ in tasks[::20]],attacking_offsides=len(cases),
         preceding_native_action=counts,preceding_touch_type=types,
         turns_into_an_accidental_touch=sum(e["offender"]["touch"]=="accidental" for e in cases))
    if targets:
        linked=[e for e in cases if "pass_targets" in e]
        summary["passes"]=sum(len(r["passes"]) for r in results)
        summary["offsides_after_logged_pass"]=len(linked)
        for j,name in enumerate(("original_target_was_offender","revised_target_was_offender","release_target_was_offender")):
            summary[name]=sum(e["pass_targets"][j]==e["offender"]["shirt"] for e in linked)
    save(output/"summary.json",summary)
    print(len(results),len(cases),counts,types,flush=True)


if __name__ == "__main__":
    main()
