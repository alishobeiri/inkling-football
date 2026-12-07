"""Measure whether a sprinting outfielder really secures the ball when credited with a first touch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import check,read,signature,verified_game
from match_store import save
from secure_a_contested_first_touch import GUIDE,opening
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"turnovers-before-the-first-goal"/"first-touch-speed"
WINDOW=80


def outcomes(s,future):
    run=1
    established=False
    lost=False
    immediate=all(z["mode"]=="normal" and z["score"]==s["score"] and z["possession"][0]==0 for z in future[:2])
    for z in future[:20]:
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            break
        team=z["possession"][0]
        if team==1:
            lost=True
            break
        run=run+1 if team==0 else 0
        established|=run>=3
    return dict(immediate_control=immediate,secured=established,lost=lost,lost_before_secured=lost and not established,
                scored=future[-1]["score"][0]-s["score"][0],conceded=future[-1]["score"][1]-s["score"][1])


def replay(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    source=trace_path(group,path)
    stamp=signature(source)
    if dest.exists():
        check(read(dest)["source"]==stamp,"Different first-touch source")
        return
    d=load(source)
    tape,states=d["tape"],d["states"]
    memory={}
    events={}
    censored=0
    for t in range(1,len(tape)):
        if states[t]["score"][1]:
            break
        event=opening(memory,t,states[t-1],states[t],tape[t])
        if event is None:
            continue
        if t+WINDOW>len(tape):
            censored+=1
        else:
            events[t]=dict(tick=t,usual=tape[t],**event,arms=dict(usual=outcomes(states[t],states[t+1:t+WINDOW+1])))
    offered={t:e for t,e in events.items() if e["menu"]}
    if offered:
        g=verified_game(path.parent,d["seed"])
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t in range(max(offered)+1):
                    if t in offered:
                        e=offered[t]
                        s=state(raw,g["view"],g["features"])
                        check(s==states[t],"Different first contested ball")
                        snap=env.get_state()
                        for label,button in (("usual",e["usual"]),("release","R"),("idle","5")):
                            if label=="idle" and e["usual"]=="5":
                                e["arms"][label]=e["arms"]["usual"]
                                continue
                            for repeat in range(1 if label=="usual" else 2):
                                env.set_state(snap)
                                future=[state(env.step(ids[keys[k]])[0][0],g["view"],g["features"])
                                        for k in (button,*tape[t+1:t+WINDOW])]
                                if label=="usual":
                                    check(future==states[t+1:t+WINDOW+1],"Original first-touch outcomes differ")
                                if repeat:
                                    check(future==before,"First-touch fork did not reproduce")
                                before=future
                            e["arms"][label]=outcomes(s,future)
                            if label=="release":
                                check("sprint" not in future[0]["sticky"],"Sprint release did not reach the engine")
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(seed=d["seed"],source=stamp,censored=censored,events=list(events.values())))


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(5)
    games=[read(OUT/group/p.name) for p in paths]
    events=[dict(seed=g["seed"],**e) for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def choose(e):
        if not e["menu"]:
            return "usual"
        key=cache.choose(e["menu"],GUIDE)
        check(key in (e["usual"],"R"),"Unexpected first-touch input")
        return "release" if key=="R" else "usual"
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(choose,events))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    arms={k:Counter() for k in ("usual","release","idle","inkling")}
    changed=set()
    for e,key in zip(events,picks,strict=True):
        if key=="release":
            changed.add(e["seed"])
        for label,arm in (("usual","usual"),("release","release"),("idle","idle"),("inkling",key)):
            a=e["arms"].get(arm,e["arms"]["usual"])
            arms[label].update(a)
            arms[label].update(changed=int(arm!="usual" and arm in e["arms"]),
                first_losses_prevented=int(e["arms"]["usual"]["lost_before_secured"] and not a["lost_before_secured"]),
                first_losses_introduced=int(a["lost_before_secured"] and not e["arms"]["usual"]["lost_before_secured"]))
    a,b=arms["usual"],arms["inkling"]
    passed=len(changed)>=3 and b["lost_before_secured"]<a["lost_before_secured"] and b["secured"]>=a["secured"] and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"]
    result=dict(matches=len(games),cases=len(events),offered=sum(bool(e["menu"]) for e in events),
                censored=sum(g["censored"] for g in games),changed_matches=len(changed),arms=arms,passed=passed)
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],choice=k) for e,k in zip(events,picks,strict=True)])
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    scoring=sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Expected native replay or score")
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(opening.__code__.co_filename)),
        source=signature(TRACES/"design.json"),method="Start on the first tick our outfielder is credited with a "
        "contested ball in our half, while sprinting, while a clean sheet remains and an opponent is within 2 m. "
        "Allow one opening per five seconds. Score every opening with eight seconds of follow-up. Compare the "
        "usual input with one sprint release and an idle control using identical remaining buttons. Verify native "
        "release and repeat each intervention. A secure recovery is three consecutive own controls, including "
        "the starting observation if it continues. Count losses before we secure possession within two seconds, "
        "and eight-second goals both ways. Require fewer such losses and preserve secure recoveries and both goal "
        "counts in both sets before testing full matches. Eight-second windows can overlap."))
    groups=read(TRACES/"design.json")["fixtures"]
    passed=True
    for group in ("public","archived"):
        paths=[Path(p) for p in groups[group]]
        if scoring:
            passed=grade(group,paths) and passed
            continue
        (OUT/group).mkdir(exist_ok=True)
        remaining=list(paths)
        with ProcessPoolExecutor(2) as pool:
            while remaining:
                ready=[p for p in remaining if trace_path(group,p).exists()]
                if not ready:
                    sleep(5)
                    continue
                list(pool.map(replay,[(group,p) for p in ready]))
                remaining=[p for p in remaining if p not in ready]
    if scoring and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            policy="secure-contested-first-touch"+suffix
            play(policy)
            if not compare(group,"reassess-duel-speed"+suffix,policy,"new_control_choices") or not read(study(policy)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
