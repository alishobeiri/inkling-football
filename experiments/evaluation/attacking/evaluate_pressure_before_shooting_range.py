"""Replay the choice of first defender before an unopposed carrier enters shooting range."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from close_an_unopposed_central_run import GUIDE,HOLD,opening
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"unopposed-carrier"
WINDOW=60
ARMS={"usual":None,"idle":"5","controlled":"c","teammate":"b"}


def measure(s,future,touches):
    stopped=next((i for i,z in enumerate(future,1) if z["mode"]!="normal" or z["score"]!=s["score"]
                  or z["possession"][0]==0),len(future))
    shots=[e for e in touches if e["team"]==1 and e["action"]==8 and e["kind"]==0 and e["tick"]<stopped]
    return dict(**metrics(s,future),shot=bool(shots),carrier_shot=any(e["shirt"]==s["possession"][1] for e in shots))


def replay(job):
    group,path=job
    dest=OUT/group/path.name
    source=trace_path(group,path)
    digest=signature(source)
    if dest.exists():
        check(read(dest)["source"]==digest,"Underlying sprint replay changed")
        return
    d=load(source)
    tape,states=d["tape"],d["states"]
    events={}
    memory={}
    censored=0
    for t in range(1,len(tape)):
        if states[t]["score"][1]:
            break
        cue=opening(memory,t,states[t-1],states[t],tape[t])
        if cue:
            if t+WINDOW>len(tape):
                censored+=1
            else:
                events[t]=dict(tick=t,original=tape[t],**cue,arms={})
    if events:
        api=observer()
        from football_loop import state
        g=verified_game(path.parent,d["seed"])
        fs=dict(g["features"],pressure=True)
        with simulator_slot(),TemporaryDirectory() as temp:
            env,keys,ids=setup(dict(g,features=fs),path)
            log=Path(temp)/"touches"
            try:
                raw=env.reset()[0]
                for t in range(max(events)+1):
                    if t in events:
                        e=events[t]
                        s=state(raw,g["view"],fs)
                        check(s==states[t],"Different unopposed run")
                        snap=env.get_state()
                        for arm,button in ARMS.items():
                            seq=list(tape[t:t+WINDOW])
                            if button:
                                seq[0]=button
                                seq[4]=HOLD[button][1] if button in HOLD else "5"
                            for repeat in range(1 if arm=="usual" else 2):
                                env.set_state(snap)
                                check(api.football_audit_open(bytes(log))==0,"Could not observe native contacts")
                                future=[]
                                try:
                                    for k,b in enumerate(seq):
                                        api.football_audit_step(k)
                                        future.append(state(env.step(ids[keys[b]])[0][0],g["view"],fs))
                                finally:
                                    api.football_audit_open(None)
                                touches=physical_log(log.read_text().splitlines())
                                if arm=="usual":
                                    check(future==states[t+1:t+WINDOW+1],"Usual trajectory differs")
                                    expected=[dict(c,tick=c["tick"]-t) for c in d["touches"] if t<=c["tick"]<t+WINDOW]
                                    check(touches==expected,"Usual native contacts differ")
                                if repeat:
                                    check(future==previous and touches==previous_touches,"Press branch failed to reproduce")
                                previous,previous_touches=future,touches
                            if button in HOLD:
                                sticky=HOLD[button][0]
                                check(sticky in future[0]["sticky"] and sticky not in future[4]["sticky"],
                                      "Pressure or release failed to reach the engine")
                            e["arms"][arm]=measure(s,future,touches)
                            if arm=="idle":
                                idle=future[3]
                            if arm in ("controlled","teammate"):
                                z=future[3]
                                # Body positions establish movement on the pitch beyond the sticky control bit.
                                e["arms"][arm]["moved_differently"]=z["ours"]!=idle["ours"]
                                e["arms"][arm]["other_moved"]=any(a!=b for j,(a,b) in enumerate(zip(
                                    z["ours"],idle["ours"],strict=True)) if j and j!=s["active"])
                        env.set_state(snap)
                    raw=env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(seed=d["seed"],source=digest,censored=censored,events=list(events.values())))


def totals(events,choices):
    out=Counter()
    for e,k in zip(events,choices,strict=True):
        v=e["arms"][k]
        old=e["arms"]["usual"]
        out.update(cases=1,changed=int(k!="usual"),shots=int(v["shot"]),carrier_shots=int(v["carrier_shot"]),
                   conceded=int(v["conceded"]),scored=int(v["scored"]),secure_regains=int(v["regain"] is not None),
                   prevented=int(old["conceded"] and not v["conceded"]),introduced=int(v["conceded"] and not old["conceded"]),
                   controlled_press=int(k=="controlled"),teammate_press=int(k=="teammate"))
    return out


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(5)
    games=[read(OUT/group/p.name) for p in paths]
    events=[dict(seed=g["seed"],**e) for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        action=cache.choose(e["menu"],GUIDE)
        keys={e["original"]:"usual","b":"teammate","c":"controlled"}
        check(action in keys,"Unlisted first defender")
        return keys[action]
    try:
        with ThreadPoolExecutor(3) as pool:
            choices=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    arms={k:totals(events,[k]*len(events)) for k in ARMS}
    arms["inkling"]=totals(events,choices)
    a,b=arms["usual"],arms["inkling"]
    changed=len({e["seed"] for e,k in zip(events,choices) if k!="usual"})
    passed=(changed>=3 and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"] and
            (b["conceded"]<a["conceded"] or b["shots"]<a["shots"] and b["secure_regains"]>=a["secure_regains"]))
    positions=sum(e["arms"]["teammate"]["other_moved"] for e in events)
    r=dict(matches=len(games),events=len(events),changed_matches=changed,censored=sum(g["censored"] for g in games),
           teammate_moved_by_04s=positions,arms=arms,passed=passed)
    save(OUT/(group+"-result.json"),r)
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],choice=k) for e,k in zip(events,choices,strict=True)])
    print(group,r,flush=True)
    return passed


def main():
    scoring=sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Expected native replay or score")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(opening.__code__.co_filename)),
        source=signature(TRACES/"design.json"),method="On every eligible clean-sheet run, compare the usual input, "
        "two idle inputs, controlled pressure, and teammate pressure. Press for four ticks then release, replaying "
        "the other native controls for six seconds. Repeat each alternative and verify both physical contacts and "
        "observations. Count shots on the initial attack, goals, and secure regains. Include every warning in both "
        "sets. Advance to full matches with live press releases only if goals scored hold up and goals against fall "
        "or both shots fall and secure regains hold up with no extra goals against."))
    groups=read(TRACES/"design.json")["fixtures"]
    passed=True
    for group in ("public","archived"):
        paths=[Path(p) for p in groups[group]]
        if scoring:
            passed=grade(group,paths) and passed
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                list(pool.map(replay,[(group,p) for p in paths]))
    if scoring and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            key="close-unopposed-carrier"+suffix
            play(key)
            if not compare(group,"reassess-duel-speed"+suffix,key,"unopposed_run_choices") or not read(study(key)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
