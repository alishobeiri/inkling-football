"""Measure the cost of a sprint release on every eligible actual release in the frozen player's games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
from time import sleep
import sys

from brake_before_the_shot import offer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from passing_targets import held_key
from play_defensive_context_through_full_time import study
from read_the_closing_speed_before_braking import GUIDE,menu
from reassess_speed_after_braking import DELAY
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player


POLICY="reassess-duel-speed"
OUT=study(POLICY)/"all-releases"
HORIZON=80


def inspect(job):
    from football_loop import state
    group,path,policy=job
    dest=OUT/group/path.name
    seed=int(path.stem[6:])
    packet=study(policy)/policy/f"seed-{seed}.json"
    stamps=[signature(path),signature(packet)]
    if dest.exists():
        saved=read(dest)
        check(saved["sources"]==stamps,"Input match changed")
        return saved
    g=verified_game(path.parent,seed)
    record=read(packet)["records"][0]
    rows=g["decisions"]
    check(record["source_sha256"]==stamps[0],"Different original fixture")
    tape=controls(record,"".join(r["reply"] for r in rows))
    changes={r["tick"]:r for r in record["changes"]}
    releases={t for t,r in changes.items() if r["key"]=="R" and t+HORIZON<=len(tape)}
    cases=[]
    if releases:
        fs=g["features"]
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                timeline=[]
                snapshots={}
                for t,b in enumerate(tape):
                    s=state(raw,g["view"],fs)
                    if t<=record["first_changed_frame"]:
                        check(s==rows[t]["state"],"Different speed candidate kickoff")
                    timeline.append(dict(state=s))
                    if t in releases:
                        snapshots[t]=env.get_state()
                    raw=env.step(ids[keys[b]])[0][0]
                end=state(raw,g["view"],fs)
                check(end["score"]==record["challenger"] and state_hash(end)==record["end"],"Full native tape changed")
                timeline.append(dict(state=end))
                for t in sorted(releases):
                    usual=changes[t]["original"]
                    initial=timeline[t]["state"]
                    check(tape[t]=="R" and offer(initial,usual) is not None,"Release absent from normal menu")
                    normal=[r["state"] for r in timeline[t+1:t+HORIZON+1]]
                    check("sprint" not in normal[0]["sticky"],"Actual release failed to clear sprint")
                    bounds=dict(released=metrics(initial,normal))
                    steer=list(tape[t:t+HORIZON])
                    steer[0]=usual
                    altered_review=t+DELAY in changes and changes[t+DELAY]["key"]=="r"
                    for arm in ("steer","steer_and_skip_review"):
                        if arm=="steer_and_skip_review":
                            if not altered_review:
                                bounds[arm]=bounds["steer"]
                                continue
                            steer[DELAY]=changes[t+DELAY]["original"]
                        first=None
                        for _ in range(2):
                            env.set_state(snapshots[t])
                            future=[state(env.step(ids[keys[b]])[0][0],g["view"],fs) for b in steer]
                            if first is not None:
                                check(first==future,"Counterfactual sprint sequence did not reproduce")
                            first=future
                        bounds[arm]=metrics(initial,first)
                    cases.append(dict(tick=t,key=usual,held=held_key(initial),resumed_at_review=altered_review,
                                      observation=menu(timeline,t,usual),arms=bounds))
            finally:
                env.close()
    result=dict(seed=seed,sources=stamps,events=cases,
                censored=sum(v["key"]=="R" for v in changes.values())-len(releases))
    save(dest,result)
    return result


def totals(events,arms):
    c=Counter()
    for e,arm in zip(events,arms,strict=True):
        v=e["arms"][arm]
        current=e["arms"]["released"]
        c.update(events=1,retained_sprint=int(arm!="released"),conceded=int(v["conceded"]),scored=int(v["scored"]),
                 regains=int(v["regain"] is not None),prevented=int(current["conceded"] and not v["conceded"]),
                 introduced=int(v["conceded"] and not current["conceded"]))
    return c


def score(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(15)
    games=[read(OUT/group/p.name) for p in paths]
    events=[e for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        chosen=cache.choose(e["observation"],GUIDE)
        check(chosen in (e["key"],"R"),"Unlisted sprint key")
        return "released" if chosen=="R" else "steer_and_skip_review"
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    result={name:totals(events,[name]*len(events)) for name in ("released","steer","steer_and_skip_review")}
    result["coached"]=totals(events,picks)
    a,b=result["released"],result["coached"]
    passed=b["retained_sprint"]>=3 and b["conceded"]<a["conceded"] and b["regains"]>=a["regains"] and b["scored"]>=a["scored"]
    save(OUT/(group+"-choices.json"),picks)
    save(OUT/(group+"-result.json"),dict(matches=len(paths),censored=sum(g["censored"] for g in games),scores=result,passed=passed))
    print(group,result,passed,flush=True)


def main():
    groups=fixtures()
    pairs=[("public",POLICY),("archived",POLICY+"-archive")]
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={g:list(map(str,groups[g])) for g,_ in pairs},
        study=signature(Path(__file__)),guide=signature(Path(menu.__code__.co_filename)),reference=signature(study(POLICY)/"design.json"),
        method="Select every actual sprint release with eight seconds remaining, including successful defenses. Replay "
               "each selected player's full tape and verify the ending hash. Compare the recorded sequence with steering "
               "while retaining sprint, and with additionally restoring the original steering input if the recorded "
               "candidate had resumed sprint at its six-tick review. All other inputs stay fixed. Replay both alternatives "
               "twice. Score the hosted context on distinct public and archive fixture groups. Overlapping horizons "
               "describe opportunities and can include the same goal."))
    for group,policy in pairs:
        if sys.argv[1:]==["score"]:
            score(group,groups[group])
            continue
        (OUT/group).mkdir(exist_ok=True)
        while not (study(policy)/"scorecard.json").exists():
            sleep(15)
        with ProcessPoolExecutor(2) as pool:
            results=list(pool.map(inspect,[(group,p,policy) for p in groups[group]]))
        print(group,sum(len(r["events"]) for r in results),"releases",flush=True)


if __name__=="__main__":
    main()
