"""Verify which other player physically touches each first-touch replay next."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from replay_coached_first_touch import OUT as PHYSICAL
from test_receivers_in_motion import CARD,OUT as BASE
from compare_dribble_pursuit import ROOT


def audit(job):
    source,group,path=job
    dest=source/"physical-contacts"/group/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    cases=json.loads((source/group/path.name.replace("match-","seed-")).read_text())["records"]
    if not cases:
        save(dest,{})
        return {}
    [c]=cases
    api=observer()
    from football_loop import state
    g=load_match(path)
    t=c["tick"]
    initial=g["decisions"][t]["state"]
    with TemporaryDirectory() as tmp, simulator_slot():
        trace=Path(tmp)/"touches"
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in g["decisions"][:t]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,g["features"])==initial
            snap=env.get_state()
            findings={}
            for m,a in c["arms"].items():
                env.set_state(snap)
                assert api.football_audit_open(bytes(trace))==0
                stop=20
                for offset,key in enumerate(a["buttons"][:20]):
                    api.football_audit_step(offset)
                    raw=env.step(ids[keys[key]])[0][0]
                    s=state(raw,12,g["features"])
                    if str(offset+1) in a["checks"]:
                        assert state_hash(s)==a["checks"][str(offset+1)]
                    if s["mode"]!="normal" or s["score"]!=initial["score"]:
                        stop=min(stop,offset+1)
                api.football_audit_open(None)
                contacts=[list(map(int,line.split()[1:])) for line in trace.read_text().splitlines() if line.startswith("T ")]
                first=next((v for v in contacts if v[0]<stop and (v[2]!=0 or v[3]!=initial["active"])),None)
                result="opponent" if first and first[2]==1 else "teammate" if first else "stoppage" if stop<20 else "no other touch"
                findings[m]=dict(first=result,contact=first)
        finally:
            api.football_audit_open(None)
            env.close()
    save(dest,findings)
    return findings


def main(source):
    group="interventions" if source==PHYSICAL else "branches"
    coach_group=group if source==PHYSICAL else "coached"
    card=json.loads(CARD.read_text())
    original=ROOT/card["match"]
    paths=list(map(Path,json.loads((BASE/"design.json").read_text())["archives"]))
    for g in {group,coach_group}:
        (source/"physical-contacts"/g).mkdir(parents=True,exist_ok=True)
    coached=audit((source,coach_group,original))
    with ProcessPoolExecutor(max_workers=2) as pool:
        cases=list(pool.map(audit,[(source,group,p) for p in paths]))
    totals={k:Counter(c[k]["first"] for c in cases if c) for k in coached}
    save(source/"verified-first-contacts.json",dict(coached=coached,independent=totals,method=
        "First physical touch by any other player in the first two seconds after the reception decision, before a restart. "
        "A deflection is counted as a touch. Each branch is reproduced from its recorded action sequence and its saved native states."))
    print(source.name,totals,flush=True)


if __name__=="__main__":
    main(PHYSICAL if sys.argv[1]=="physical" else BASE/"closing-pressure" if sys.argv[1]=="closing" else BASE)
