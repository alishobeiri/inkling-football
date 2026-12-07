"""Check which defender actually arrived after each tested outfielder-first decision."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

from defender_before_keeper import race
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from shot_preparation import metres
from test_defender_before_keeper import MODES,OUT


def measure(path):
    from football_loop import state
    out=OUT/"defender-arrivals"/path.name
    if out.is_file():
        return json.loads(out.read_text())
    cases=json.loads((OUT/"branches"/path.name.replace("match-","seed-")).read_text())["records"]
    if not cases:
        save(out,[])
        return []
    case,=cases
    g=load_match(path);t=case["tick"];fs=g["features"]
    s=g["decisions"][t]["state"]
    runner=race(s)["shirt"]
    records=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            obs=env.reset()[0]
            for r in g["decisions"][:t]:
                obs=env.step(ids[r["action"]])[0][0]
            assert state(obs,12,fs)==s
            snap=env.get_state()
            for mode in MODES:
                arm=case["arms"][mode]
                env.set_state(snap)
                close=False;stop=False;selected=None;regained=False
                for age,key in enumerate(arm["buttons"][:20],1):
                    raw=env.step(ids[keys[key]])[0][0]
                    z=state(raw,12,fs)
                    if str(age) in arm["checks"]:
                        assert state_hash(z)==arm["checks"][str(age)]
                    if age==1:
                        selected=z["active"]
                    if not stop and z["mode"]=="normal" and z["score"]==s["score"] and z["possession"] in (s["possession"],[-1,-1],[0,runner]):
                        if age<=8 and dist(metres(z["ball"]),metres(z["ours"][runner]))<=2:
                            close=True
                        regained=regained or z["possession"]==[0,runner]
                    else:
                        stop=True
                records.append(dict(mode=mode,seed=g["seed"],tick=t,runner=runner,selected=selected,opening=arm["buttons"][0],
                                    reached_in_08s=close,runner_regain_in_2s=regained))
        finally:
            env.close()
    save(out,records)
    return records


def main():
    from pathlib import Path
    (OUT/"defender-arrivals").mkdir(exist_ok=True)
    paths=[Path(p) for p in json.loads((OUT/"design.json").read_text())["archives"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for group in pool.map(measure,paths) for r in group]
    summary={}
    for mode in MODES:
        events=[r for r in rows if r["mode"]==mode]
        switches=[r for r in events if r["opening"]=="w"]
        summary[mode]=dict(positions=len(events),reached_in_08s=sum(r["reached_in_08s"] for r in events),
                           runner_regain_in_2s=sum(r["runner_regain_in_2s"] for r in events),
                           switches=len(switches),selected_intended=sum(r["runner"]==r["selected"] for r in switches))
    save(OUT/"defender-arrivals.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
