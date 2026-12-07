"""Verify first opposing pass contacts in the matched counterattack replays."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_actions import OUT, splits
from match_store import load_match,save


def observe(path):
    root=OUT/"read"
    dest=root/"physical-first-pass"/path.name
    if dest.is_file():
        return json.loads(dest.read_text())
    cases=json.loads((root/"hosted-read"/path.name.replace("match-","seed-")).read_text())["records"]
    if not cases:
        save(dest,{});return {}
    case,=cases
    api=observer()
    from football_loop import state
    game=load_match(path);rows=game["decisions"];t=case["tick"];s=rows[t]["state"];carrier=s["possession"][1]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,path)
        trace=Path(tmp)/"contacts";result={}
        try:
            raw=env.reset()[0]
            for r in rows[:t]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,game["features"])==s
            snap=env.get_state()
            for mode,arm in case["arms"].items():
                env.set_state(snap);assert api.football_audit_open(bytes(trace))==0
                states=[s]
                for j,key in enumerate(arm["buttons"][:60]):
                    api.football_audit_step(j)
                    raw=env.step(ids[keys[key]])[0][0]
                    z=state(raw,12,game["features"]);states.append(z)
                    if str(j+1) in arm["checks"]:
                        assert state_hash(z)==arm["checks"][str(j+1)]
                api.football_audit_open(None)
                stop=next((j for j,z in enumerate(states) if z["mode"]!="normal" or z["score"]!=s["score"]),len(states))
                change=next((j for j,z in enumerate(states[:stop]) if z["possession"][0]>=0 and
                             z["possession"]!=[1,carrier]),stop)
                taps=[list(map(int,line.split()[1:])) for line in trace.read_text().splitlines() if line.startswith("T ")]
                kick=next((v for v in taps if 0<=v[0]<min(40,change) and v[2]==1 and v[3]==carrier and
                           v[4] in (4,5,6) and v[5]==0),None)
                first=None
                if kick:
                    for j in range(kick[0]+1,stop):
                        owner=states[j]["possession"]
                        if owner[0]>=0 and owner!=[1,carrier]:
                            first=dict(owner=owner,metres=round((states[kick[0]]["ball"][0]-states[j]["ball"][0])*54.4,2))
                            break
                result[mode]=dict(kick_tick=kick[0] if kick else None,first=first)
        finally:
            api.football_audit_open(None);env.close()
    save(dest,result);return result


if __name__=="__main__":
    dest=OUT/"read/physical-first-pass";dest.mkdir(exist_ok=True)
    counts={m:Counter() for m in ("usual","read")}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(observe,splits()["hosted"]):
            for m,a in r.items():
                received=a["first"] is not None and a["first"]["owner"][0]==1
                counts[m].update(cases=1,physical_passes=a["kick_tick"] is not None,completed=received,
                    forward_3m=received and a["first"]["metres"]>=3,
                    intercepted=a["first"] is not None and a["first"]["owner"][0]==0)
    save(OUT/"read/physical-first-pass.json",counts);print(counts,flush=True)
