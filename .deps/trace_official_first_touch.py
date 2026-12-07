from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from replay_official_first_touch import OUT,PARENT

def trace(f):
    api=observer()
    from football_loop import state
    folder=Path(json.loads((PARENT/"qualification.json").read_text())["path"])
    path=folder/f.name.replace("seed-","match-");g=load_match(path)
    [r]=json.loads(f.read_text())["records"];t=r["start"];arm=r["arms"]["short outlet"]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);contact=Path(tmp)/"contact"
        try:
            raw=env.reset()[0]
            for row in g["decisions"][:t]:raw=env.step(ids[row["action"]])[0][0]
            states=[state(raw,12,g["features"])];assert states[0]==g["decisions"][t]["state"]
            assert api.football_audit_open(bytes(contact))==0
            for i,k in enumerate(arm["buttons"][:60]):
                api.football_audit_step(i);raw=env.step(ids[keys[k]])[0][0]
                states.append(state(raw,12,g["features"]))
            api.football_audit_open(None)
            lines=[q.split() for q in contact.read_text().splitlines()]
            touches=[(int(q[1]),int(q[3]),int(q[4]),int(q[5])) for q in lines if q[0]=="T" and q[6]=="0"]
            first=next((i for i,team,n,fn in touches if i<25 and team==0 and n==r["shirt"] and fn==4),None)
            receipt=None
            if first is not None:
                for s in states[first+1:min(len(states),first+41)]:
                    if s["mode"]!="normal":break
                    if s["possession"][0]==1 or s["possession"][0]==0 and s["possession"][1]!=r["shirt"]:
                        receipt=s["possession"];break
            return dict(seed=r["seed"],target=r["outlet"][2],requested=arm["requested_short"],physical_short_kick=first,first_recipient=receipt,
                        early_contacts=[l for l in touches if l[0]<20])
        finally:api.football_audit_open(None);env.close()

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:rs=list(pool.map(trace,sorted((OUT/"replays").glob("seed-*.json"))))
    assert len(rs)==3;save(OUT/"short-outlet-contacts.json",rs);print(rs)
