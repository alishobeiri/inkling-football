"""Measure whether the receiver shown at a defensive short-pass request is conditional on keeping aim."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import HORIZON, OUT as SOURCE, physical_log, resolve
from hard_evals import check, read, signature, verified_game
from match_store import save
from pass_release_direction import near_passer
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT


OUT = SOURCE/"hold-the-requested-heading"


def run_arm(env, api, log, snap, game, tick, request, keys, ids, hold):
    from football_loop import state

    env.set_state(snap)
    rows = game["decisions"]
    opening = rows[tick]["state"]
    passer = request["passer"]
    aim = held_key(opening)
    pending = True
    states = [opening]
    touches = []
    changed = []
    for offset in range(HORIZON):
        current = states[-1]
        usual = rows[tick+offset]["reply"]
        key = usual
        pending = pending and offset < 16 and near_passer(current,passer) and current["score"] == opening["score"]
        if hold and offset and pending and usual in (*UNIT,"5") and usual != aim:
            if usual != "5" or held_key(current) != aim:
                key = aim
                changed.append(offset)
        # Flush each tick so the control intervention ends as soon as a physical kick occurs.
        check(api.football_audit_open(bytes(log)) == 0,"Cannot open local pass contact log")
        try:
            api.football_audit_step(offset)
            raw = env.step(ids[keys[key]])[0][0]
        finally:
            api.football_audit_open(None)
        step_touches = physical_log(log.read_text().splitlines())
        if any((p["team"],p["shirt"]) != (0,passer) or (p["action"] in (4,5,6,7,8) and p["kind"] == 0)
               for p in step_touches):
            pending = False
        touches.extend(step_touches)
        s = state(raw,game["view"],game["features"])
        if not hold:
            index = tick+offset+1
            expected = rows[index]["state"] if index < len(rows) else game["final_state"]
            check(s==expected,"Original outlet did not reproduce")
        states.append(s)
    outcome = resolve(dict(passer=passer,tick=0),states,touches,[p["tick"] for p in touches])
    return dict(kick=outcome["kick"],next_touch=outcome["first_touch"],direct_goal=outcome["direct_goal"],changed=changed,
                scored=states[-1]["score"][0]-opening["score"][0],conceded=states[-1]["score"][1]-opening["score"][1])


def inspect(job):
    group,path=job
    dest=OUT/group/path.name
    contacts=SOURCE/group/path.name
    fingerprint=signature(contacts)
    if dest.exists():
        result=read(dest)
        check(result["source"]==fingerprint,"Source contacts changed")
        return result
    original=read(contacts)
    check(original["source"]==signature(path),"Source match changed")
    events={r["tick"]:r for r in original["events"] if r["predicted"] is not None}
    decisions=[]
    if events:
        api=observer()
        from football_loop import state
        game=verified_game(path.parent,original["seed"])
        rows=game["decisions"]
        with TemporaryDirectory() as tmp,simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for tick in range(max(events)+1):
                    if tick in events:
                        request=events[tick]
                        check(state(raw,game["view"],game["features"])==rows[tick]["state"],"Different pass request")
                        snap=env.get_state()
                        def run(hold):
                            return run_arm(env,api,Path(tmp)/"touch",snap,game,tick,request,keys,ids,hold)
                        usual,held=run(False),run(True)
                        check(held==run(True),"Holding the same aim did not reproduce")
                        source=request["kick"]
                        replay=usual["kick"]
                        expected=dict(source,tick=source["tick"]-tick) if source else None
                        check(expected==replay and usual["direct_goal"]==request["direct_goal"],"Recorded pass contact differs")
                        decisions.append(dict(tick=tick,forecast=request["predicted"],usual=usual,held=held))
                        env.set_state(snap)
                    raw=env.step(ids[rows[tick]["action"]])[0][0]
            finally:
                env.close()
    result=dict(seed=original["seed"],source=fingerprint,events=decisions)
    save(dest,result)
    return result


def totals(events):
    result={}
    for name in ("usual","held"):
        c=Counter()
        for e in events:
            arm=e[name]
            kick=arm["kick"]
            c.update(requests=1,changed=int(bool(arm["changed"])),conceded=arm["conceded"],scored=arm["scored"])
            if not kick or kick["target"] is None:
                continue
            guess=e["forecast"]
            target=kick["target"]
            c.update(targets=1,correct=int(guess==target),actual_keeper=int(target==0),named_keeper=int(guess==0),
                     correct_keeper=int(target==guess==0),first_touch_theirs=int(bool(arm["next_touch"] and arm["next_touch"]["team"]==1)))
            if all(e[k]["kick"] and e[k]["kick"]["target"] is not None for k in ("usual","held")):
                c.update(paired_targets=1,paired_correct=int(guess==target),paired_keeper_forecasts=int(guess==0),
                         paired_correct_keeper=int(target==guess==0))
        result[name]=c
    return result


def main():
    groups={g:p for g,p in fixtures().items() if g in ("public","archived")}
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(SOURCE/"design.json"),
        method="Include every forecastable near-goal short-pass request. From its exact native snapshot, replay "
               "the normal buttons, then hold the request heading on subsequent steering inputs while the same "
               "passer is in reach. Stop changing inputs on contact, loss of control, or after 15 ticks. Verify "
               "normal states and the physical target, repeat the held arm, and report missing kicks and target "
               "accuracy on jointly executed kicks. All later controls follow the original tape for five seconds."))
    result={}
    with ProcessPoolExecutor(2) as pool:
        for group,paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            while not all((SOURCE/group/p.name).exists() for p in paths):
                sleep(15)
            games=list(pool.map(inspect,[(group,p) for p in paths]))
            result[group]=dict(matches=len(games),arms=totals([e for game in games for e in game["events"]]))
            save(OUT/"results.json",result)
            print(group,result[group],flush=True)


if __name__=="__main__":
    main()
