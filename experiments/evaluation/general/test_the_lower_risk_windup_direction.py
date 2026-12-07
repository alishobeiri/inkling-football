"""Score a one-button pass redirection on physical contacts and five-second score changes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_short_pass_interception_risk import OUT as FIT
from grade_keeper_outlets_before_contact import HORIZON, OUT as CONTACTS, physical_log, resolve
from hard_evals import check, read, signature, verified_game
from match_store import save
from replay_box_entry_choices import fixtures
from show_a_lower_risk_pass_during_windup import GUIDE, offer
from test_counterattack_outlet_context import cached_player


OUT=FIT/"one-steering-input"


def outcome(e,states):
    touch=e["first_touch"]
    return dict(target=e["kick"]["target"] if e["kick"] else None,
                next_team=touch["team"] if touch else None,next_shirt=touch["shirt"] if touch else None,
                received=bool(touch and touch["team"]==0 and touch["shirt"]!=e["passer"]),
                scored=states[-1]["score"][0]-states[0]["score"][0],
                conceded=states[-1]["score"][1]-states[0]["score"][1],untouched_goal=e["direct_goal"])


def inspect(job):
    group,path=job
    dest=OUT/group/path.name
    source=CONTACTS/group/path.name
    stamps=[signature(path),signature(source)]
    if dest.exists():
        saved=read(dest)
        check(saved["hashes"]==stamps,"Source pass fixture changed")
        return saved
    game=verified_game(path.parent,int(path.stem[6:]))
    rows=game["decisions"]
    timeline=[r["state"] for r in rows]+[game["final_state"]]
    data=read(source)
    check(data["source"]==stamps[0],"Pass events came from another fixture")
    model=read(FIT/"model.json")
    records=[]
    offered={}
    for e in data["events"]:
        t=e["tick"]
        usual=rows[t+2]["reply"]
        o=offer(rows,t+2,usual,model)
        r=dict(tick=t,usual=usual,offer=o,normal=outcome(e,timeline[t:t+HORIZON+1]))
        records.append(r)
        if o:
            offered[t]=r
    if offered:
        api=observer()
        from football_loop import state
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(game,path)
            log=Path(tmp)/"touches"
            try:
                raw=env.reset()[0]
                for t in range(max(offered)+1):
                    if t in offered:
                        r=offered[t]
                        snap=env.get_state()
                        check(state(raw,game["view"],game["features"])==timeline[t],"Different pass setup")
                        for mode in ("normal","alternate","repeat"):
                            env.set_state(snap)
                            states=[timeline[t]]
                            check(api.football_audit_open(bytes(log))==0,"Cannot log pass contacts")
                            try:
                                for j in range(HORIZON):
                                    b=r["offer"]["other"] if j==2 and mode!="normal" else rows[t+j]["reply"]
                                    api.football_audit_step(j)
                                    raw_step=env.step(ids[keys[b]])[0][0]
                                    states.append(state(raw_step,game["view"],game["features"]))
                            finally:
                                api.football_audit_open(None)
                            touches=physical_log(log.read_text().splitlines())
                            contact=resolve(dict(tick=0,passer=timeline[t]["active"]),states,touches,[v["tick"] for v in touches])
                            result=outcome(contact,states)
                            if mode=="normal":
                                check(states==timeline[t:t+HORIZON+1] and result==r["normal"],"Original pass differs")
                            elif mode=="alternate":
                                r["alternate"]=result
                                alternate_states=states
                            else:
                                check(alternate_states==states and result==r["alternate"],"Repeated alternate differs")
                        env.set_state(snap)
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    result=dict(seed=game["seed"],hashes=stamps,events=records)
    save(dest,result)
    return result


def totals(events,picks):
    c=Counter()
    for e,k in zip(events,picks,strict=True):
        r=e[k]
        c.update(requests=1,changed=int(k=="alternate"),kicks=int(r["target"] is not None),
                 first_opponent=int(r["next_team"]==1),first_teammate=int(r["received"]),
                 conceded=r["conceded"],scored=r["scored"],untouched_goals=int(r["untouched_goal"]))
    return c


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(10)
    events=[e for p in paths for e in read(OUT/group/p.name)["events"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        o=e["offer"]
        if not o:
            return "normal"
        key=cache.choose(o["text"],GUIDE)
        check(key in (o["usual"],o["other"]),"Unlisted wind-up direction")
        return "alternate" if key==o["other"] else "normal"
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    normal=totals(events,["normal"]*len(events))
    chosen=totals(events,picks)
    all_other=totals(events,["alternate" if e["offer"] else "normal" for e in events])
    passed=(chosen["changed"]>=3 and chosen["first_opponent"]<normal["first_opponent"] and
            all(chosen[k]>=normal[k] for k in ("first_teammate","scored","kicks")) and chosen["conceded"]<=normal["conceded"])
    result=dict(matches=len(paths),normal=normal,always_lower_estimate=all_other,inkling=chosen,passed=passed)
    save(OUT/(group+"-choices.json"),picks)
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    check(read(FIT/"results.json")["archived"]["passed"],"Arrival estimate did not transfer")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(coach=signature(Path(offer.__code__.co_filename)),model=signature(FIT/"model.json"),
        evaluator=signature(Path(__file__)),method="At the second tick after a defensive short pass request, compare "
        "the planned steering input with an adjacent heading if its estimated opponent-first risk is at least ten "
        "percentage points lower and it offers an onside outfielder with no more than three metres lost. Include all "
        "eligible requests, even when no kick was completed. Change exactly one button. Verify the original native "
        "states and physical contact, and repeat the alternate trajectory. Advance on fewer opponent-first touches "
        "with no lost teammate touches, kicks, goals for or goal protection on both fixture groups."))
    groups=fixtures()
    passed=True
    for group in ("public","archived"):
        if sys.argv[1:]==["score"]:
            passed=grade(group,groups[group]) and passed
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                list(pool.map(inspect,[(group,p) for p in groups[group]]))
    if sys.argv[1:]==["score"] and passed:
        from play_defensive_context_through_full_time import main as play,study
        for name in ("steer-the-ground-outlet","steer-the-ground-outlet-archive"):
            play(name)
            if not read(study(name)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
