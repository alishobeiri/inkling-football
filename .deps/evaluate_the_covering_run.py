"""From the same early pressure warnings, test one step to screen the lane behind the runner."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_pressure_before_shooting_range import OUT as PRESS,WINDOW,measure
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from hard_event_metrics import screened
from match_store import save
from screen_the_unopposed_carrier import GUIDE,offer
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=PRESS/"goal-side-cover"


def metrics(s,future,contacts):
    result=measure(s,future,contacts)
    n=s["active"]
    result["screened"]=any(z["possession"]==s["possession"] and z["mode"]=="normal" and z["score"]==s["score"]
                           and screened(z,n,s["possession"][1]) for z in future[:6])
    return result


def replay(job):
    group,path=job
    base=PRESS/group/path.name
    source=trace_path(group,path)
    dest=OUT/group/path.name
    hashes=[signature(source),signature(base)]
    if dest.exists():
        check(read(dest)["sources"]==hashes,"Source press fork changed")
        return
    d=load(source)
    archive=read(base)
    check(archive["source"]==hashes[0],"Native warning and trajectory disagree")
    states,tape=d["states"],d["tape"]
    events={}
    for old in archive["events"]:
        t=old["tick"]
        cue=offer(states[t],tape[t])
        if cue:
            events[t]=dict(tick=t,usual=tape[t],arms={},**cue)
    if events:
        api=observer()
        from football_loop import state
        g=verified_game(path.parent,d["seed"])
        with simulator_slot(),TemporaryDirectory() as temp:
            env,keys,ids=setup(g,path)
            log=Path(temp)/"touches"
            try:
                raw=env.reset()[0]
                for t in range(max(events)+1):
                    if t in events:
                        check(state(raw,g["view"],g["features"])==states[t],"Different covering opportunity")
                        snap=env.get_state()
                        e=events[t]
                        for k in dict.fromkeys([e["usual"],e["heading"],"5"]):
                            for repeat in range(1 if k==e["usual"] else 2):
                                env.set_state(snap)
                                check(api.football_audit_open(bytes(log))==0,"Cannot log shot contacts")
                                future=[]
                                try:
                                    for j,b in enumerate((k,*tape[t+1:t+WINDOW])):
                                        api.football_audit_step(j)
                                        future.append(state(env.step(ids[keys[b]])[0][0],g["view"],g["features"]))
                                finally:
                                    api.football_audit_open(None)
                                contacts=physical_log(log.read_text().splitlines())
                                if k==e["usual"]:
                                    expected=[dict(c,tick=c["tick"]-t) for c in d["touches"] if t<=c["tick"]<t+WINDOW]
                                    check(future==states[t+1:t+WINDOW+1] and contacts==expected,"Usual cover path diverged")
                                if repeat:
                                    check(future==last and contacts==previous_contacts,"Cover fork did not reproduce")
                                last,previous_contacts=future,contacts
                            e["arms"][k]=metrics(states[t],future,contacts)
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(sources=hashes,seed=d["seed"],warnings=len(archive["events"]),events=list(events.values())))


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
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
    changed=set()
    arms={k:Counter() for k in ("usual","inkling","cover","idle")}
    for e,pick in zip(events,picks,strict=True):
        check(pick in (e["usual"],e["heading"]),"Unlisted screening decision")
        if pick!=e["usual"]:
            changed.add(e["seed"])
        for label,k in (("usual",e["usual"]),("inkling",pick),("cover",e["heading"]),("idle","5")):
            v=e["arms"][k]
            arms[label].update(changed=int(k!=e["usual"]),shots=int(v["shot"]),conceded=int(v["conceded"]),
                scored=int(v["scored"]),regains=int(v["regain"] is not None),screened=int(v["screened"]))
    a,b=arms["usual"],arms["inkling"]
    passed=(len(changed)>=3 and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"] and
            (b["conceded"]<a["conceded"] or b["shots"]<a["shots"] and b["regains"]>=a["regains"]))
    result=dict(matches=len(games),warnings=sum(g["warnings"] for g in games),offers=len(events),
                changed_matches=len(changed),arms=arms,passed=passed)
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],key=k) for e,k in zip(events,picks,strict=True)])
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    scoring=sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Use native replay or score")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),parent=signature(PRESS/"design.json"),
        coach=signature(Path(offer.__code__.co_filename)),method="Use exactly the earlier unopposed-run triggers. "
        "Test a covering direction only when it differs from both the usual and held directions and current "
        "motion misses the projected shooting lane by more than two metres. Compare usual, cover, and idle "
        "with six seconds of identical remaining inputs. Verify every state and native kick and repeat both "
        "alternative inputs. Count shots on the original attack, six-second goals and regains, and whether "
        "the original shirt screened the carrier within 0.6 seconds. Require at least three changed matches "
        "and preserved scoring on both groups, with fewer concessions or fewer shots, no additional concessions "
        "and at least as many regains, before full-match testing."))
    passed=True
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        paths=[Path(p) for p in paths]
        if scoring:
            passed=grade(group,paths) and passed
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                remaining=list(paths)
                while remaining:
                    ready=[p for p in remaining if (PRESS/group/p.name).exists()]
                    if not ready:
                        sleep(5)
                        continue
                    list(pool.map(replay,[(group,p) for p in ready]))
                    remaining=[p for p in remaining if p not in ready]
    if scoring and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            key="screen-central-run"+suffix
            play(key)
            if not compare(group,"reassess-duel-speed"+suffix,key,"early_screen_choices") or not read(study(key)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
