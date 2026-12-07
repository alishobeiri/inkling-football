"""Measure native contacts and time-to-event outcomes on the frozen Hard replay situations."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from hard_evals import ROOT, TRIALS, check, read, signature, verified_game
from hard_event_metrics import compare,measure
from hard_replay_evals import FINISHING,PACK,REGRESSIONS,pack
from match_store import save

FOLDERS={"ordinary":PACK,"regressions":REGRESSIONS,"finishing":FINISHING}
OUT=TRIALS/"event-replays-v1"


def contacts(lines):
    from attribute_native_offside_touches import FUNCTION,TOUCH
    targets={}
    events=[]
    for line in lines:
        tag,*fields=line.split()
        if tag not in ("P","T","W"):continue
        step,ms,team,shirt,action=map(int,fields[:5])
        if step<1:continue
        key=ms,team,shirt
        if tag=="P":
            targets[key]=int(fields[7])
            continue
        events.append(dict(step=step,ms=ms,team=team,shirt=shirt,
                           action=FUNCTION[action] if tag=="T" else "offside whistle",type=TOUCH[int(fields[5])]))
    for e in events:
        if (e["ms"],e["team"],e["shirt"]) in targets:
            e["target"]=targets[e["ms"],e["team"],e["shirt"]]
    return events


def inspect_case(job):
    case,record,match,output,pack_hash=job
    sys.path.insert(0,str(ROOT/".deps"))
    from build_referee_touch_observer import OUT as touch_library
    lib=touch_library.with_name("referee-pass-observer")
    sys.path.insert(0,str(lib))
    import _gameplayfootball
    check(Path(_gameplayfootball.__file__).resolve()==lib/"_gameplayfootball.so","Expected native contact observer")
    from evaluate_inkling import simulator_slot
    from finish_ground_outlet_matches import setup,state_hash
    from football_loop import state
    stamp=dict(pack=pack_hash,source=signature(ROOT/record["source"]),trace=signature(match),
               observer=signature(lib/"_gameplayfootball.so"),metrics=signature(ROOT/"hard_event_metrics.py"),
               evaluator=signature(ROOT/"hard_event_evals.py"))
    dest=output/(case["id"]+".json")
    if dest.is_file() and read(dest)["verified"]==stamp:
        return len(read(dest)["buttons"])
    seed,t=case["seed"],case["tick"]
    game=verified_game(match.parent,seed);fs=game["features"];rows=game["decisions"];usual=record["usual"]
    source=next(r for r in read(ROOT/record["source"])["records"] if r["seed"]==seed and r["tick"]==t)
    check(set(source["arms"])==set(case["buttons"]) and source["choices"]["usual"]==usual==rows[t]["reply"],
          "Source menu differs from the frozen case")
    api=ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    api.football_audit_step.restype=None
    output_arms={}
    with TemporaryDirectory() as temp, simulator_slot():
        env,keys,ids=setup(game,match)
        try:
            raw=env.reset()[0]
            for i in range(t):
                if i%100==0:check(state(raw,12,fs)==rows[i]["state"],"Native prefix diverged")
                raw=env.step(ids[rows[i]["action"]])[0][0]
            initial=state(raw,12,fs)
            check(initial==rows[t]["state"],"Different opening state")
            snap=env.get_state()
            for k,arm in source["arms"].items():
                buttons=arm["buttons"]
                check(buttons[0]==k and len(buttons)==80,"Expected a complete eight-second future")
                if k==usual:
                    check(buttons=="".join(row["reply"] for row in rows[t:t+80]),"Different incumbent inputs")
                recorded=None
                physical=None
                for attempt in range(2):
                    env.set_state(snap)
                    trace=Path(temp)/"contacts"
                    check(api.football_audit_open(bytes(trace))==0,"Native contact observer failed to open")
                    future=[]
                    try:
                        for j,button in enumerate(buttons,1):
                            api.football_audit_step(j)
                            z=state(env.step(ids[keys[button]])[0][0],12,fs)
                            if k==usual:
                                expected=rows[t+j]["state"] if t+j<len(rows) else game["final_state"]
                                check(z==expected,"Usual future diverged from its full-match observation")
                            future.append(z)
                    finally:
                        api.football_audit_open(None)
                    events=contacts(trace.read_text().splitlines())
                    check(state_hash(future[-1])==arm["end"],"Native end state differs from the frozen branch")
                    if attempt:
                        check(physical==events and recorded==future,"Native observations or contacts changed on replay")
                    else:
                        recorded,physical=future,events
                m=measure(initial,recorded,physical,case["task"])
                check(all(m[n]==record["outcomes"][k][n] for n in ("goals_for","goals_against")),
                      "An event score disagrees with the frozen goal label")
                output_arms[k]=dict(events=physical,metrics=m)
        finally:
            env.close()
    save(dest,dict(id=case["id"],seed=seed,tick=t,task=case["task"],usual=usual,match=str(match),
                   buttons=output_arms,verified=stamp))
    return len(output_arms)


def jobs(selected):
    sys.path.insert(0,str(ROOT/".deps"))
    from qualify_unranked_defender_options import OUT as defender_matches
    from test_a_reachable_standing_or_sliding_challenge import STUDY as tackle_matches
    from test_turn_during_an_unreleased_pass import MATCHES as outlet_matches
    from test_central_runner_from_the_wing import MATCHES as wing_matches
    roots={"shoot, carry or pass":defender_matches,"outlet under pressure":outlet_matches,
           "standing or sliding challenge":tackle_matches,"covering a runner":defender_matches,
           "crossing from the wing":wing_matches}
    for name in selected:
        folder=FOLDERS[name];cases,answers=pack(folder);out=OUT/name;out.mkdir(parents=True,exist_ok=True)
        stamp=signature(folder/"manifest.json")
        for c in cases:
            r=answers[c["id"]]
            phase=Path(r["source"]).parent.name.split("-")[0]
            arm="challenger"
            if name=="finishing":phase,arm="screen","current"
            paths=list(roots[c["task"]].glob(f"{phase}-*/{arm}/match-{c['seed']}.json"))
            check(len(paths)==1,f"Expected one verified source for {c['id']}")
            yield c,r,paths[0],out,stamp


def score(folder, report):
    cases,_=pack(folder)
    check(report["pack_sha256"]==signature(folder/"manifest.json") and
          set(report["picks"])=={c["id"] for c in cases},"Different replay pack or missing predictions")
    name=next(k for k,v in FOLDERS.items() if v==folder)
    tasks=defaultdict(list);changes=[]
    for c in cases:
        r=read(OUT/name/(c["id"]+".json"))
        check(r["id"]==c["id"] and r["verified"]["pack"]==report["pack_sha256"] and
              r["verified"]["metrics"]==signature(ROOT/"hard_event_metrics.py") and
              r["verified"]["evaluator"]==signature(ROOT/"hard_event_evals.py"),"Rebuild outdated event measurements")
        a,b=r["usual"],report["picks"][c["id"]]
        check(b in r["buttons"],"Unmeasured native button")
        old,new=(r["buttons"][k]["metrics"] for k in (a,b))
        tasks[c["task"]].append((old,new))
        if a!=b:changes.append(dict(id=c["id"],usual=a,chosen=b,events=str(OUT/name/(c["id"]+".json"))))
    return dict(pack=name,matches_of_interest=changes,tasks={k:compare(v) for k,v in tasks.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    build=sub.add_parser("build")
    build.add_argument("--pack",choices=tuple(FOLDERS),action="append")
    build.add_argument("--workers",type=int,default=3)
    grade=sub.add_parser("score")
    grade.add_argument("report",type=Path)
    grade.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=="build":
        work=list(jobs(args.pack or list(FOLDERS)))
        with ProcessPoolExecutor(args.workers) as pool:branches=sum(pool.map(inspect_case,work))
        print(f"Verified {len(work)} starting positions and {branches} eight-second button continuations")
    else:
        report=read(args.report)
        folder=next(v for v in FOLDERS.values() if signature(v/"manifest.json")==report["pack_sha256"])
        r=score(folder,report)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        save(args.out,r)
        print(args.out)


if __name__=="__main__":
    main()
