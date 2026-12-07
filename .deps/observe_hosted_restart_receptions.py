"""Replay both the controlled shirt and the physical touches after an airborne free kick."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from attribute_native_offside_touches import FUNCTION, TOUCH
from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from shot_preparation import metres
from test_hosted_restart_switch import MODES, OUT


def describe(states, contacts, buttons):
    initial = states[0]
    stop = next((j for j, s in enumerate(states)
                 if s["score"] != initial["score"] or s["mode"] != "normal"), len(states))
    first = next((j for j in range(1, min(stop, 81)) if states[j]["possession"][0] >= 0), None)
    switches = [dict(tick=j, before=states[j]["active"], after=states[j+1]["active"])
                for j, key in enumerate(buttons[:2]) if key == "w"]
    result = dict(opening=buttons[:2], switches=switches, first=None, secure_two_seconds=False)
    if first is None:
        return result
    side, shirt = states[first]["possession"]
    other = next((j for j in range(first+1, stop) if states[j]["possession"][0]==1-side), None)
    physical = [c for c in contacts if first-3 <= c["tick"] < first and
                (c["side"],c["shirt"])==(side,shirt)]
    # An airborne clearance is unowned. Credit two seconds only if the side still has it
    # at that instant, and the opponent, a whistle or a score never intervened.
    end = first+20
    secure = end < stop and (other is None or other>end) and states[end]["possession"][0]==side
    result.update(first=[first, side, shirt], first_touch=physical[-1] if physical else None,
                  secure_two_seconds=secure, opponent_after_ticks=other-first if other else None)
    if side==0 and shirt==0:
        result.update(keeper_depth_m=round(metres(states[first]["ours"][0])[0]+54.4,2),
                      keeper_touches=[c for c in contacts if first-3<=c["tick"]<min(first+35,stop)
                                      and c["side"]==0 and c["shirt"]==0])
    return result


def observe(job, output=OUT, metrics=None):
    group, path = job
    cases=json.loads((output/group/path.name.replace("match-","seed-")).read_text())["records"]
    if not cases:
        return {}
    case,=cases
    dest=output/"reception-contacts"/group/path.name
    if dest.is_file():
        return json.loads(dest.read_text())
    api=observer()
    from football_loop import state
    game=load_match(path)
    t=case["tick"]; fs=game["features"]
    with TemporaryDirectory() as folder, simulator_slot():
        trace=Path(folder)/"contacts"
        env, keys, ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for row in game["decisions"][:t]:
                raw=env.step(ids[row["action"]])[0][0]
            initial=state(raw,game["view"],fs)
            assert initial==game["decisions"][t]["state"]
            snap=env.get_state()
            results={}
            for mode, arm in case["arms"].items():
                env.set_state(snap)
                assert api.football_audit_open(bytes(trace))==0
                states=[initial]
                for j,key in enumerate(arm["buttons"][:101]):
                    api.football_audit_step(j)
                    raw=env.step(ids[keys[key]])[0][0]
                    s=state(raw,game["view"],fs)
                    if str(j+1) in arm["checks"]:
                        assert state_hash(s)==arm["checks"][str(j+1)]
                    states.append(s)
                api.football_audit_open(None)
                contacts=[]
                for line in trace.read_text().splitlines():
                    if line.startswith("T "):
                        j,ms,side,n,act,kind=map(int,line.split()[1:])
                        contacts.append(dict(tick=j,side=side,shirt=n,action=FUNCTION[act],touch=TOUCH[kind]))
                results[mode]=describe(states,contacts,arm["buttons"])
                if metrics is not None:
                    results[mode].update(metrics(game,t,states,contacts))
        finally:
            api.football_audit_open(None)
            env.close()
    save(dest,results)
    return results


if __name__=="__main__":
    paths=[Path(p) for p in json.loads((OUT/"design.json").read_text())["sources"]]
    for group in ("known","prospective"):
        (OUT/"reception-contacts"/group).mkdir(parents=True,exist_ok=True)
        jobs=[(group,p) for p in paths if (OUT/group/p.name.replace("match-","seed-")).is_file()]
        assert len(jobs)==(4 if group=="known" else 36)
        totals={mode:Counter() for mode in MODES}
        with ProcessPoolExecutor(max_workers=3) as pool:
            for result in pool.map(observe,jobs):
                for mode, d in result.items():
                    tally=totals[mode];first=d["first"]
                    tally.update(starts=1, switch_buttons=len(d["switches"]),
                                 changed_shirt=sum(s["before"]!=s["after"] for s in d["switches"]),
                                 switched_to_keeper=sum(s["after"]==0 for s in d["switches"]))
                    if first is not None and first[1]==0:
                        tally.update(ours_first=1, secure_2s=d["secure_two_seconds"],keeper_first=first[2]==0)
        save(OUT/("first-control-"+group+".json"),totals)
        print(group,totals,flush=True)
