"""Identify what happens physically when Inkling turns instead of attempting a risky outlet."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from match_store import save
from replay_box_entry_choices import fixtures
from replay_the_way_out_of_an_own_half_turnover import OUT as BRANCHES,grade
from short_pass_projection import UNIT

OUT=BRANCHES/"what-changes-at-the-ball"
KICKS={4:"p",5:"l",6:"h",7:"header",8:"s"}


def inspect(job):
    group,path=job
    packet=BRANCHES/group/path.name.replace("match-","seed-")
    dest=OUT/group/packet.name
    hashes=[signature(path),signature(packet)]
    if dest.exists():
        record=read(dest)
        check(record["hashes"]==hashes,"Changed outlet action tape")
        return record["events"]
    events=[e for e in read(packet)["records"] if e["choices"]["valued"] in UNIT]
    results=[]
    if events:
        api=observer()
        from football_loop import state
        g=verified_game(path.parent,int(path.stem[6:]))
        rows=g["decisions"]
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                cursor=0
                for e in sorted(events,key=lambda e:e["tick"]):
                    t=e["tick"]
                    while cursor<t:
                        raw=env.step(ids[rows[cursor]["action"]])[0][0]
                        cursor+=1
                    opening=rows[t]["state"];n=opening["active"]
                    check(state(raw,12,g["features"])==opening,"Turn begins in another position")
                    snapshot=env.get_state()
                    arms={}
                    for name in ("usual","valued"):
                        selected=e["choices"][name]
                        arm=e["arms"][selected];tape=arm["buttons"]
                        env.set_state(snapshot)
                        log=Path(tmp)/(str(t)+"-"+name)
                        check(api.football_audit_open(bytes(log))==0,"Open physical observer")
                        states=[opening]
                        for i,k in enumerate(tape):
                            api.football_audit_step(i)
                            raw=env.step(ids[keys[k]])[0][0]
                            states.append(state(raw,12,g["features"]))
                        api.football_audit_open(None)
                        check(state_hash(states[-1])==arm["end"] and grade(states[1:],opening)==arm["outcomes"],
                              "Different eight-second branch outcome")
                        touches=physical_log(log.read_text().splitlines())
                        valid=lambda z:z["score"]==opening["score"] and z["mode"]=="normal"
                        limit=next((i for i,z in enumerate(states) if not valid(z)),len(states))
                        first_other=next((c for c in touches if c["tick"]<limit and (c["team"],c["shirt"])!=(0,n)),None)
                        kick=next((c for c in touches if c["tick"]<min(limit,16) and (not first_other or c["ms"]<first_other["ms"])
                                  and c["team"]==0 and c["shirt"]==n and c["action"] in KICKS and c["kind"]==0),None)
                        next_kick=next((i for i,k in enumerate(tape[1:11],1)
                                        if i<limit and states[i]["active"]==n and states[i]["possession"]==[0,n]
                                        and k in ("p","l","h","s")
                                        and (not first_other or first_other["tick"]>=i)),None)
                        arms[name]=dict(kick=kick,next_request=next_kick,
                            rival_first_tick=first_other["tick"] if first_other and first_other["team"] else None,
                            first_other=[first_other["team"],first_other["shirt"]] if first_other else None,
                            lost=arm["outcomes"]["loss"],ga=arm["outcomes"]["ga"])
                    env.set_state(snapshot);raw=env.unwrapped.observation()[0]
                    results.append(dict(seed=g["seed"],tick=t,passer=n,previous=e["choices"]["usual"],turn=e["choices"]["valued"],arms=arms))
            finally:
                api.football_audit_open(None);env.close()
    save(dest,dict(hashes=hashes,events=results))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),branches=signature(BRANCHES/"design.json"),
        method="For every scored-context choice that changed an own-half pass to a turn, restore the exact match and "
        "replay both actual eight-second continuations. Observe the carrier's deliberate kick, its engine-selected target "
        "and the first different player to physically touch. Count early challenges before the requested pass and quick "
        "repeat pass inputs from the same carrier. Reconcile both native endpoints and all scored outcomes."))
    for group in ("public","archived"):
        while not (BRANCHES/(group+"-scorecard.json")).is_file():
            sleep(5)
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            cases=[e for rows in pool.map(inspect,[(group,p) for p in fixtures()[group]]) for e in rows]
        counts=Counter()
        for e in cases:
            a,b=[e["arms"][k] for k in ("usual","valued")]
            k=a["kick"];alt=b["kick"]
            counts.update(cases=1,original_physical=k is not None,turn_physical=alt is not None,
                          physical_requested=bool(k and KICKS[k["action"]]==e["previous"]),
                          repeated_from_carrier_by_03s=b["next_request"] is not None and b["next_request"]<=3,
                          original_challenged_by_03s=a["rival_first_tick"] is not None and a["rival_first_tick"]<=3 and not k,
                          turn_challenged_by_03s=b["rival_first_tick"] is not None and b["rival_first_tick"]<=3 and not alt,
                          identical_kick=bool(k and alt and (k["ms"],k["action"],k["target"])==(alt["ms"],alt["action"],alt["target"])),
                          both_no_kick=k is None and alt is None,same_first_other=a["first_other"]==b["first_other"],
                          original_loss=a["lost"],turn_loss=b["lost"])
        save(OUT/(group+"-summary.json"),counts)
        print(group,counts,flush=True)


if __name__=="__main__":
    main()
