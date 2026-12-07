"""Pair the keeper call with ordinary play and an idle-input control on observable breakaways."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import TRIALS,check,read,signature,verified_game
from isolated_keeper_decision import opportunity
from match_store import save
from shot_preparation import M


ROOT=TRIALS/"defender-trailing-ball-v1"
OUT=ROOT/"uncovered-keeper-runs"
HORIZON=80


def simulate(args):
    from football_loop import state
    group,path=args
    dest=OUT/group/path.name
    stamp=dict(trace=signature(path),evaluator=signature(Path(__file__)),trigger=signature(Path(opportunity.__code__.co_filename)))
    if dest.is_file():
        record=read(dest)
        check(record["stamp"]==stamp,"Different fixture or keeper experiment")
        return record
    g=verified_game(path.parent,int(path.stem[6:]))
    fs=dict(g["features"],keeper_rush={})
    rows=g["decisions"]
    starts={}
    last=-HORIZON
    for t,row in enumerate(rows):
        if row["state"]["score"][1]:
            break
        if t-last<HORIZON or t+HORIZON>len(rows):
            continue
        if (f:=opportunity(rows,t)) is not None:
            starts[t]=f
            last=t
    cases=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(dict(g,features=fs),path)
            try:
                raw=env.reset()[0]
                for t in range(max(starts)+1):
                    if t in starts:
                        s=rows[t]["state"]
                        check(state(raw,12,fs)==s,"Different opening despite same input tape")
                        snap=env.get_state()
                        movements={}
                        arms={}
                        for arm in ("usual","idle","rush"):
                            buttons=[r["reply"] for r in rows[t:t+HORIZON]]
                            if arm!="usual":
                                buttons[0]="g" if arm=="rush" else "5"
                                buttons[6]="G" if arm=="rush" else "5"
                            repeats=[]
                            for _ in range(2 if arm!="usual" else 1):
                                env.set_state(snap)
                                repeats.append([state(env.step(ids[keys[k]])[0][0],12,fs) for k in buttons])
                            z=repeats[-1]
                            expected=[rows[j]["state"] if j<len(rows) else g["final_state"] for j in range(t+1,t+1+HORIZON)]
                            check(z==(expected if arm=="usual" else repeats[0]),"Nonrepeatable keeper replay")
                            if arm=="rush":
                                check("keeper_rush" in z[0]["sticky"] and "keeper_rush" not in z[6]["sticky"],"Keeper call or release missing")
                            movements[arm]=[p["ours"][0] for p in z[:10]]
                            arms[arm]=dict(**metrics(s,z),max_keeper_depth=max((1+p["ours"][0][0])*M for p in z[:10]))
                        env.set_state(snap)
                        cases.append(dict(tick=t,facts=starts[t],usual=rows[t]["reply"],arms=arms,
                                          moved=movements["rush"]!=movements["idle"]))
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    result=dict(seed=g["seed"],stamp=stamp,cases=cases)
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    root=ROOT/"regain-sequences/current/learned-approach-warning"
    groups={k:list(map(Path,v)) for k,v in read(root/"design.json")["fixtures"].items() if k in ("public","archived")}
    frozen_json(OUT/"design.json",dict(fixtures={k:list(map(str,v)) for k,v in groups.items()},horizon=HORIZON,
        trigger=signature(Path(opportunity.__code__.co_filename)),method="From the first observable uncovered "
        "central breakaway while the clean sheet stands, compare original play, a keeper call released after "
        "six ticks, and two idle buttons at identical times. No defender can come within 2.5 metres on projected "
        "paths in the next second. Exclude an open square pass. Include further chances at least eight seconds "
        "apart. Check actual keeper movement and goals with the same remaining inputs."))
    report={}
    with ProcessPoolExecutor(3) as pool:
        for group,paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            records=list(pool.map(simulate,[(group,p) for p in paths]))
            cases=[c for r in records for c in r["cases"]]
            totals={}
            for arm in ("usual","idle","rush"):
                a=Counter()
                for c in cases:
                    base,v=c["arms"]["usual"],c["arms"][arm]
                    a.update(conceded=v["conceded"],scored=v["scored"],secure_regains=v["regain"] is not None,
                             prevented=base["conceded"] and not v["conceded"],introduced=v["conceded"] and not base["conceded"])
                totals[arm]=a
            report[group]=dict(matches=len(records),breakaways=len(cases),keeper_moved=sum(c["moved"] for c in cases),arms=totals)
            save(OUT/"results.json",report)
            print(group,report[group],flush=True)


if __name__=="__main__":
    main()
