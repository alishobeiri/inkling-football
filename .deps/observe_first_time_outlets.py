"""Check whether a requested early pass was physically kicked and who collected it."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from first_time_regain_outlet import outlet
from match_store import load_match,save
from test_first_time_regain_outlet import MODES,OUT


def replay(path,group="branches",target="native-passes"):
    dest=OUT/target/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    rec=json.loads((OUT/group/path.name.replace("match-","seed-")).read_text())["records"]
    if not rec:
        save(dest,{});return {}
    c,=rec;api=observer()
    from football_loop import state
    g=load_match(path);fs=g["features"];t=c["tick"];s=g["decisions"][t]["state"];n=s["active"]
    expected=outlet(s)[1]["shirt"]
    with TemporaryDirectory() as folder, simulator_slot():
        trace=Path(folder)/"touches";env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in g["decisions"][:t]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,fs)==s
            snap=env.get_state()
            report={}
            for m,a in c["arms"].items():
                env.set_state(snap);assert api.football_audit_open(bytes(trace))==0
                states=[s]
                for j,key in enumerate(a["buttons"][:50]):
                    api.football_audit_step(j)
                    raw=env.step(ids[keys[key]])[0][0]
                    z=state(raw,12,fs);states.append(z)
                    if str(j+1) in a["checks"]:
                        assert state_hash(z)==a["checks"][str(j+1)]
                api.football_audit_open(None)
                stop=next((j for j,z in enumerate(states) if z["mode"]!="normal" or z["score"]!=s["score"]),len(states))
                taps=[list(map(int,line.split()[1:])) for line in trace.read_text().splitlines() if line.startswith("T ")]
                contact=next((v for v in taps if 0<=v[0]<min(stop,15) and v[2:]==[0,n,4,0]),None)
                target=None
                if contact:
                    for z in states[contact[0]+1:stop]:
                        side,shirt=z["possession"]
                        if side==1 or (side==0 and shirt!=n):
                            target=[side,shirt];break
                report[m]=dict(request_at_start=a["buttons"][0]=="p",contact=contact[0] if contact else None,
                               next_owner=target,expected=expected,shirt=n)
        finally:
            api.football_audit_open(None);env.close()
    save(dest,report);return report


def main():
    (OUT/"native-passes").mkdir(exist_ok=True)
    ps=[Path(p) for p in json.loads((OUT/"design.json").read_text())["archives"]]
    pending=list(ps);active=set();records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for path in pending.copy():
                if len(active)>=2:
                    break
                if (OUT/"branches"/path.name.replace("match-","seed-")).exists():
                    active.add(pool.submit(replay,path));pending.remove(path)
            for f in active.copy():
                if f.done():
                    result=f.result()
                    if result:
                        records.append(result)
                    active.remove(f)
            if pending or active:
                time.sleep(2)
    summary={}
    for m in MODES:
        c=Counter()
        for r in records:
            a=r[m];target=a["next_owner"]
            c.update(positions=1,requested_at_start=a["request_at_start"],short_pass_contacts=a["contact"] is not None,
                teammate=bool(target and target[0]==0),interception=bool(target and target[0]==1),
                original_predicted_recipient=target==[0,a["expected"]])
        summary[m]=c
    save(OUT/"physical-passes.json",summary);print(summary,flush=True)


if __name__=="__main__":
    main()
