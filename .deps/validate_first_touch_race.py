"""Check projected arrival against physical first contact on separate incumbent fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from compare_first_touch_race import OUT
from compare_pass_and_touch_together import OUT as COMBINED
from compare_regain_first_headings import sample
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from first_touch_race import distances
from match_store import load_match,save
from probe_contested_sprint import OUT as SPRINT


def verify(path):
    api=observer()
    from football_loop import state
    g=load_match(path);pick=sample(g)
    if not pick:return
    start=pick[0];fs=g["features"]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);contact=Path(tmp)/"touches"
        try:
            raw=env.reset()[0]
            for r in g["decisions"][:start]:raw=env.step(ids[r["action"]])[0][0]
            s=state(raw,12,fs);assert s==g["decisions"][start]["state"]
            ours,rival,n=distances(s)
            assert api.football_audit_open(bytes(contact))==0
            for i,r in enumerate(g["decisions"][start:start+20]):
                api.football_audit_step(i);raw=env.step(ids[r["action"]])[0][0]
                assert state(raw,12,fs)==g["decisions"][start+i+1]["state"]
            api.football_audit_open(None)
            events=[l.split() for l in contact.read_text().splitlines() if l.startswith("T ")]
            first=next((v for v in events if v[6]=="0"),None)
        finally:api.football_audit_open(None);env.close()
    return dict(seed=g["seed"],tick=start,ours_closer=ours<rival,distances=[ours,rival],marker=n,team=None if first is None else int(first[3]))


if __name__=="__main__":
    ps=[p for f in [COMBINED/"development/usual",SPRINT/"full-matches/confirmation/usual"] for p in sorted(f.glob("match-*.json"))]
    assert len(ps)==len({p.stem for p in ps})==40
    with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for r in pool.map(verify,ps) if r]
    counts={k:Counter(r["team"] for r in rs if r["ours_closer"]==v) for k,v in (("ours closer",True),("opponent as close or closer",False))}
    save(OUT/"independent-contacts.json",dict(counts=counts,positions=rs));print(counts,flush=True)
