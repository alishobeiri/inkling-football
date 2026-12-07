"""Replay the outfielder's choice on every qualifying keeper advance before the first concession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from cover_the_open_side_of_the_keeper import GUIDE, advance, opening
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from short_pass_projection import UNIT
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT=TRACES.parent/"keeper-advance-cover"
WINDOW=50


def replay(job):
    from football_loop import state
    group,path=job
    source=trace_path(group,path)
    checksum=signature(source)
    dest=OUT/group/path.name
    if dest.exists():
        data=read(dest)
        check(data["source"]==checksum,"Source sprint match has changed")
        return
    d=load(source)
    tape,states=d["tape"],d["states"]
    first=next((t for t,s in enumerate(states) if s["score"][1]),None)
    events={}
    censored=0
    memory={}
    for t,usual in enumerate(tape):
        if first is not None and t>=first:
            break
        a=opening(memory,t,states[t],usual)
        if not a:
            continue
        if t+WINDOW>len(tape):
            censored+=1
            continue
        events[t]=dict(**a,tick=t,usual=usual,called_keeper="g" in tape[max(0,t-20):t],
                       arms=dict(usual=metrics(states[t],states[t+1:t+WINDOW+1])))
    offers={t:e for t,e in events.items() if e["menu"]}
    if offers:
        game=verified_game(path.parent,d["seed"])
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for t in range(max(offers)+1):
                    if t in offers:
                        e=offers[t]
                        snap=env.get_state()
                        check(state(raw,game["view"],game["features"])==states[t],"Different advance before fork")
                        for arm in ("usual","cover","four","idle"):
                            count=1 if arm=="usual" else 2
                            if arm=="idle" and tape[t]=="5":
                                e["arms"][arm]=e["arms"]["usual"]
                                continue
                            for repeat in range(count):
                                env.set_state(snap)
                                future=[]
                                observation=states[t]
                                duration=0
                                pursuing=True
                                for k,original in enumerate(tape[t:t+WINDOW]):
                                    button=original
                                    if k==0 and arm!="usual":
                                        button="5" if arm=="idle" else e["heading"]
                                        duration=int(arm!="idle")
                                    elif 0<k<4 and arm=="four" and pursuing:
                                        current=advance(observation)
                                        pursuing=bool(current and current["runner"]==e["runner"] and
                                                      current["active"]==e["active"] and original in (*UNIT,"5") and
                                                      current["heading"] in UNIT and current["target_gap"]>=1 and
                                                      current["clearance"]>=1)
                                        if pursuing:
                                            button=current["heading"]
                                            duration+=1
                                    observation=state(env.step(ids[keys[button]])[0][0],game["view"],game["features"])
                                    future.append(observation)
                                if arm=="usual":
                                    check(future==states[t+1:t+WINDOW+1],"Different ordinary five-second continuation")
                                if repeat:
                                    check(future==previous,"Keeper-cover continuation failed to reproduce")
                                previous=future
                            e["arms"][arm]=metrics(states[t],future)
                            if arm=="cover":
                                e["cover_applied"]=held_key(future[0])==e["heading"]
                            if arm=="four":
                                e["steering_ticks"]=duration
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(seed=d["seed"],source=checksum,first_goal=first,events=list(events.values()),censored=censored))


def totals(events,arms):
    c=Counter()
    for e,arm in zip(events,arms,strict=True):
        base=e["arms"]["usual"]
        v=e["arms"].get(arm,base)
        c.update(goals_for=int(v["scored"]),goals_against=int(v["conceded"]),regains=int(v["regain"] is not None),
                 prevented=int(base["conceded"] and not v["conceded"]),introduced=int(not base["conceded"] and v["conceded"]))
    return c


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(5)
    games=[read(OUT/group/p.name) for p in paths]
    events=[e for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        if not e["menu"]:
            return "usual"
        key=cache.choose(e["menu"],GUIDE)
        check(key in (e["usual"],e["heading"]),"Unknown outfield button")
        return "cover" if key==e["heading"] else "usual"
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for player in cache.specialists.values():
            player.db.close()
    arms={k:totals(events,[k]*len(events)) for k in ("usual","cover","four","idle")}
    arms["inkling"]=totals(events,picks)
    old,new=arms["usual"],arms["inkling"]
    passed=(picks.count("cover")>=3 and new["goals_against"]<old["goals_against"] and
            new["goals_for"]>=old["goals_for"] and new["regains"]>=old["regains"])
    result=dict(matches=len(games),first_goals=sum(g["first_goal"] is not None for g in games),advances=len(events),
                covered_first_goals=sum(any(e["arms"]["usual"]["conceded"] for e in g["events"]) for g in games),
                offered=sum(bool(e["menu"]) for e in events),applied=sum(bool(e.get("cover_applied")) for e in events),
                explicit_calls=sum(e["called_keeper"] for e in events),choices_changed=picks.count("cover"),arms=arms,
                censored=sum(g["censored"] for g in games),passed=passed)
    save(OUT/(group+"-choices.json"),[dict(seed=g["seed"],tick=e["tick"],choice=b)
         for (g,e),b in zip(((g,e) for g in games for e in g["events"]),picks,strict=True)])
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    scoring=sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Use no argument for native replay or score for hosted choices")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(implementation=signature(Path(__file__)),
                prompt=signature(Path(opening.__code__.co_filename)),source=signature(TRACES/"design.json"),
                method="A five-second cooldown separates the keeper advances in each match. While our sheet is clean, "
                "compare the same outfielder's usual input, one tick of steering behind the advancing keeper, "
                "up to four steering ticks while the same opportunity lasts, and idle. Use ordinary remaining "
                "buttons and repeat each alternative from the identical native state. Inkling chooses between the "
                "usual and single covering input. Count all advances, false alarms and first goals outside the window. "
                "Require fewer conceded goals and preserve recoveries and goals scored on both fixture sets."))
    groups=read(TRACES/"design.json")["fixtures"]
    qualified=True
    for group in ("public","archived"):
        paths=[Path(p) for p in groups[group]]
        if scoring:
            qualified=grade(group,paths) and qualified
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
    if scoring and qualified:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            policy="cover-keeper-advance"+suffix
            play(policy)
            if not compare(group,"reassess-duel-speed"+suffix,policy,"keeper_cover_choices") or not read(study(policy)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
