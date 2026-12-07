"""Replay interrupted turns on actual sprint-player possessions, including successful original defenses."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from complete_the_turn_after_easing_off import GUIDE,menu
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"steer-after-release"
WINDOW=80


def inspect(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    p=trace_path(group,path)
    stamp=signature(p)
    if dest.exists():
        saved=read(dest)
        check(saved["source"]==stamp,"Underlying sprint trajectory changed")
        return saved
    d=load(p)
    states,tape=d["states"],d["tape"]
    events=[]
    offered={}
    releases=[a for a in d["changes"] if a["key"]=="R"]
    for a in releases:
        t=a["tick"]+1
        if t+WINDOW>len(tape):
            continue
        s=states[t]
        intended=a["original"]
        usual=tape[t]
        check(tape[t-1]=="R" and "sprint" not in s["sticky"],"Missing verified release")
        text=menu(states[t-1],s,intended,usual)
        event=dict(tick=t,original=usual,intended=intended,was_turn=held_key(states[t-1])!=intended,
                   menu=text,arms=dict(usual=metrics(s,states[t+1:t+WINDOW+1])))
        events.append(event)
        if text:
            offered[t]=event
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
                        check(s==states[t],"Different handoff after releasing sprint")
                        snap=env.get_state()
                        for arm,button in (("usual",tape[t]),("turn",e["intended"]),("idle","5")):
                            if arm=="idle" and button==tape[t]:
                                e["arms"][arm]=e["arms"]["usual"]
                                continue
                            for repeat in range(1 if arm=="usual" else 2):
                                env.set_state(snap)
                                future=[state(env.step(ids[keys[b]])[0][0],g["view"],g["features"])
                                        for b in [button,*tape[t+1:t+WINDOW]]]
                                if arm=="usual":
                                    check(future==states[t+1:t+WINDOW+1],"Actual follow-up changed")
                                elif repeat:
                                    check(original==future,"Repeated alternate follow-up differs")
                                else:
                                    original=future
                            e["arms"][arm]=metrics(s,future)
                            if arm=="turn":
                                e["heading_applied"]=held_key(future[0])==button
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    result=dict(seed=d["seed"],source=stamp,events=events,censored=len(releases)-len(events))
    save(dest,result)
    return result


def totals(events,picks):
    c=Counter()
    for e,key in zip(events,picks,strict=True):
        base=e["arms"]["usual"]
        a=e["arms"][key]
        c.update(releases=1,changed=int(key!="usual"),scored=int(a["scored"]),conceded=int(a["conceded"]),
                 regains=int(a["regain"] is not None),prevented=int(base["conceded"] and not a["conceded"]),
                 introduced=int(a["conceded"] and not base["conceded"]))
    return c


def grade(group,paths):
    while not all((OUT/group/p.name).is_file() for p in paths):
        sleep(10)
    games=[read(OUT/group/p.name) for p in paths]
    events=[e for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        if not e["menu"]:
            return "usual"
        key=cache.choose(e["menu"],GUIDE)
        check(key in (e["intended"],e["original"]),"Unlisted follow-up action")
        return "turn" if key==e["intended"] else "usual"
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for player in cache.specialists.values():
            player.db.close()
    scores={k:totals(events,[k if k in e["arms"] else "usual" for e in events]) for k in ("usual","turn","idle")}
    scores["inkling"]=totals(events,picks)
    a,b=(scores[k] for k in ("usual","inkling"))
    passed=b["changed"]>=3 and b["conceded"]<a["conceded"] and b["regains"]>=a["regains"] and b["scored"]>=a["scored"]
    result=dict(matches=len(games),offered=sum(bool(e["menu"]) for e in events),interrupted=sum(e["was_turn"] for e in events),
                applied=sum(e.get("heading_applied",False) for e in events),censored=sum(g["censored"] for g in games),
                arms=scores,passed=passed)
    save(OUT/(group+"-choices.json"),picks)
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),prompt=signature(Path(menu.__code__.co_filename)),
        source=signature(TRACES/"design.json"),method="Start on the exact tick after each actual sprint release. "
        "If it displaced a turn that remains available to the same outfielder against the attack, offer the original "
        "turn and the new intended action. Compare the existing next input, the deferred turn, and a single idle "
        "input. Verify both alternative eight-second native continuations twice. Keep all other buttons fixed. "
        "Score unchanged opportunities too. Require fewer concessions and preserve goals scored and secure regains "
        "on both sets before testing the live player. Overlapping eight-second windows can include the same goal."))
    groups=fixtures()
    passed=True
    for group in ("public","archived"):
        paths=groups[group]
        if sys.argv[1:]==["score"]:
            passed=grade(group,paths) and passed
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                waiting=list(paths)
                while waiting:
                    ready=[p for p in waiting if trace_path(group,p).exists()]
                    if not ready:
                        sleep(5)
                        continue
                    list(pool.map(inspect,[(group,p) for p in ready]))
                    waiting=[p for p in waiting if p not in ready]
    if sys.argv[1:]==["score"] and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            challenger="turn-after-release"+suffix
            play(challenger)
            better=compare(group,"reassess-duel-speed"+suffix,challenger,"turn_after_release")
            if not better or not read(study(challenger)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
