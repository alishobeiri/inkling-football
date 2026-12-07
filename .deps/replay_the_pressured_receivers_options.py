"""Replay every offered turn or ground pass and score the hosted decision at that same receiving position."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from compare_the_next_touch_under_pressure import GUIDE,carrying_lanes,options,routes
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import check,read,signature,verified_game
from match_store import save
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"receiving-under-pressure"/"turn-or-ground-pass"
WINDOW=50


def outcomes(s,future):
    start=metres(s["ball"])[0]
    advanced=False
    teammate=False
    loss=False
    for z in future[:20]:
        if z["score"]!=s["score"] or z["mode"]!="normal":
            break
        side,shirt=z["possession"]
        if side==1:
            loss=True
            break
        if side==0:
            teammate|=shirt!=s["active"]
            advanced|=metres(z["ball"])[0]>=start+5
    return dict(loss=loss,advance=advanced,teammate=teammate,goals_for=future[-1]["score"][0]-s["score"][0],
                goals_against=future[-1]["score"][1]-s["score"][1])


def replay(job):
    from football_loop import state
    group,path=job
    p=trace_path(group,path)
    dest=OUT/group/path.name
    stamp=signature(p)
    if dest.exists():
        check(read(dest)["source"]==stamp,"Receiver trace changed")
        return
    d=load(p)
    states,tape=d["states"],d["tape"]
    events={}
    censored=0
    for t,key in enumerate(tape):
        cue=options(states,t,key)
        if cue:
            if t+WINDOW>len(tape):
                censored+=1
            else:
                events[t]=dict(tick=t,usual=key,arms={},**cue)
    if events:
        g=verified_game(path.parent,d["seed"])
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t in range(max(events)+1):
                    if t in events:
                        e=events[t]
                        s=state(raw,g["view"],g["features"])
                        check(s==states[t],"Different state at reception")
                        snap=env.get_state()
                        for b in dict.fromkeys([*e["buttons"],"5"]):
                            for repeat in range(1 if b==tape[t] else 2):
                                env.set_state(snap)
                                future=[state(env.step(ids[keys[z]])[0][0],g["view"],g["features"])
                                        for z in (b,*tape[t+1:t+WINDOW])]
                                if b==tape[t]:
                                    check(future==states[t+1:t+WINDOW+1],"Usual reception changed")
                                if repeat:
                                    check(future==previous,"Different paired reception continuation")
                                previous=future
                            e["arms"][b]=outcomes(s,future)
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(seed=d["seed"],source=stamp,censored=censored,events=list(events.values())))


def grade(group,paths):
    while not all((OUT/group/p.name).is_file() for p in paths):
        sleep(5)
    games=[read(OUT/group/p.name) for p in paths]
    events=[dict(seed=g["seed"],**e) for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(lambda e:cache.choose(e["menu"],GUIDE),events))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    counts={k:Counter() for k in ("usual","inkling","turn_if_offered","pass_if_offered","idle")}
    changed=set()
    for e,b in zip(events,picks,strict=True):
        check(b in e["buttons"],"Unlisted receipt choice")
        usual=e["usual"]
        if b!=usual:
            changed.add(e["seed"])
        turn=next((z for z in e["buttons"] if z not in (usual,"p")),usual)
        for label,key in (("usual",usual),("inkling",b),("turn_if_offered",turn),
                          ("pass_if_offered","p" if "p" in e["buttons"] else usual),("idle","5")):
            v=e["arms"][key]
            c=counts[label]
            c.update(v)
            c.update(changed=int(usual!=key),ground_pass=int(key=="p"),
                     losses_prevented=int(e["arms"][usual]["loss"] and not v["loss"]),
                     losses_introduced=int(v["loss"] and not e["arms"][usual]["loss"]))
    a,b=counts["usual"],counts["inkling"]
    passed=bool(len(changed)>=3 and b["loss"]<a["loss"] and b["advance"]>=a["advance"]
                and b["goals_for"]>=a["goals_for"] and b["goals_against"]<=a["goals_against"])
    result=dict(matches=len(games),positions=len(events),censored=sum(g["censored"] for g in games),
                matches_changed=len(changed),pass_available=sum("p" in e["buttons"] for e in events),arms=counts,passed=passed)
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],key=b) for e,b in zip(events,picks,strict=True)])
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    scoring=sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Expected native replay or score")
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),prompt=signature(Path(options.__code__.co_filename)),
        lanes=signature(Path(carrying_lanes.__code__.co_filename)),outlets=signature(Path(routes.__code__.co_filename)),
        source=signature(TRACES/"design.json"),method="Use only observed shirts, positions and held actions to locate "
        "a same-team reception followed by half a second of uninterrupted control and a defender within three metres. "
        "Offer the usual run, a turn that improves projected clearance by 0.75 m when available, and a short ground "
        "pass if the current aim offers an onside outfielder with lane and arrival space. Exclude urgent original "
        "kicks. Replay each listed input and idle with the same remaining five seconds. Score two-second losses, "
        "five-metre progress and teammate possession, and five-second goals both ways. Require fewer losses with "
        "progress and both goal counts preserved, in at least three changed matches, on each set before full matches."))
    groups=read(TRACES/"design.json")["fixtures"]
    passed=True
    for group in ("public","archived"):
        paths=[Path(p) for p in groups[group]]
        if scoring:
            passed=grade(group,paths) and passed
            continue
        (OUT/group).mkdir(exist_ok=True)
        pending=list(paths)
        with ProcessPoolExecutor(2) as pool:
            while pending:
                ready=[p for p in pending if trace_path(group,p).is_file()]
                if not ready:
                    sleep(5)
                    continue
                list(pool.map(replay,[(group,p) for p in ready]))
                pending=[p for p in pending if p not in ready]
    if scoring and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            policy="pressured-receiver-next-touch"+suffix
            play(policy)
            if not compare(group,"reassess-duel-speed"+suffix,policy,"next_touch_choices") or not read(study(policy)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
