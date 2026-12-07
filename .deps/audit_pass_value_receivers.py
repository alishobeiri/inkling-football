"""Compare the forecast recipient with actual contact and control in held-out pass replays."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from compare_pass_roles_in_matches import OUT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from replay_outlet_afterstates import files

PASS_FUNCTION = {"p": 4, "l": 5, "h": 6}


def first_release(lines, states, passer, kick):
    contacts = [line.split() for line in lines if line.startswith("T ")]
    for _, tick, _, team, shirt, function, touch, *_ in contacts:
        t = int(tick)
        if touch != "0":
            continue
        if t >= 25 or states[t]["mode"] != "normal" or int(team) == 1:
            break
        if int(shirt) != passer:
            break
        if int(function) in (4, 5, 6, 8):
            return t if int(function) == PASS_FUNCTION[kick] else None
    return None


def classify(arm, states, lines, capture_location=False):
    passer = states[0]["active"]
    release = first_release(lines, states, passer, arm["kick"])
    result = dict(aim=arm["aim"], kick=arm["kick"], predicted=arm["shirt"], release=release)
    if release is None:
        return dict(result, outcome="no confirmed matching kick")
    for tick,s in enumerate(states[release+1:release+41],release+1):
        if s["mode"] != "normal" or s["score"] != states[0]["score"]:
            return dict(result, outcome="restart or goal")
        team, who = s["possession"]
        extra = {}
        if capture_location and team in (0,1) and (team == 1 or who != passer):
            from shot_preparation import metres
            extra = dict(control_tick=tick, control_metres=metres(s["theirs" if team else "ours"][who]))
        if team == 1:
            return dict(result, outcome="opponent first", actual=who, **extra)
        if team == 0 and who != passer:
            label = "predicted teammate" if who == arm["shirt"] else "different teammate"
            return dict(result, outcome=label, actual=who, **extra)
    return dict(result, outcome="no different player controls within four seconds")


def audit(job, capture_location=False):
    stage, path, *sources = job
    api = observer()
    from football_loop import state
    game = load_match(path)
    source = sources[0] if sources else OUT.parent
    [sample] = json.loads((source/stage/path.name.replace("match-", "seed-")).read_text())["records"]
    start = sample["tick"]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, keys, ids = setup(game, path)
        trace = Path(tmp)/"touches"
        try:
            obs = env.reset()[0]
            for row in game["decisions"][:start]:
                obs = env.step(ids[row["action"]])[0][0]
            initial = state(obs, 12, game["features"])
            assert initial == game["decisions"][start]["state"]
            snap = env.get_state()
            records = []
            for arm in sample["arms"]:
                env.set_state(snap)
                states = [initial]
                assert api.football_audit_open(bytes(trace)) == 0
                for t, key in enumerate(arm["buttons"][:65]):
                    api.football_audit_step(t)
                    obs = env.step(ids[keys[key]])[0][0]
                    states.append(state(obs, 12, game["features"]))
                api.football_audit_open(None)
                records.append(classify(arm, states, trace.read_text().splitlines(), capture_location))
            return dict(seed=game["seed"], tick=start, options=records)
        finally:
            api.football_audit_open(None)
            env.close()


if __name__ == "__main__":
    jobs = [("fresh", p) for p in files("fresh")]
    jobs += [("roles_new", p) for p in sorted((OUT/"development/usual").glob("match-*.json"))]
    assert len({p.stem for _, p in jobs}) == 60
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases = list(pool.map(audit, jobs))
    counts = {name: Counter() for name in ["all", *PASS_FUNCTION]}
    for case in cases:
        assert len(case["options"]) == 6
        for arm in case["options"]:
            for key in ("all", arm["kick"]):
                counts[key][arm["outcome"]] += 1
    report = dict(positions=len(cases), counts=counts, cases=cases,
                  method="Replay six archived button sequences at each native state, check the requested kick at physical contact, and count the first different player controlling within four seconds. Opponent contact or a different teammate touching before the kick ends the release check.")
    save(OUT/"receiver-audit.json", report)
    print(counts)
