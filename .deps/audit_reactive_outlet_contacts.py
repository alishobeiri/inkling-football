"""Verify the saved counterfactuals and measure which first-touch requests produce real ground passes."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from attribute_native_offside_touches import LIB
from collect_reactive_outlets import OUT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from receipt_outlet import read
from test_receipt_outlet_matches import STUDY

DEST=STUDY/"contacts"
STRIDE=200


def audit(job):
    group,path=job
    out=DEST/group/path.name
    if out.exists():return
    observer=LIB.with_name("referee-pass-observer")
    sys.path.insert(0,str(observer))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve()==observer/"_gameplayfootball.so"
    from football_loop import state
    api=ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    source=json.loads((OUT/group/path.name.replace("match-","seed-")).read_text())["records"]
    game=load_match(path);rs=game["decisions"];fs=game["features"]
    fronts={};data=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        trace=Path(tmp)/"contacts"
        assert api.football_audit_open(bytes(trace))==0
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];j=0
            for r in source:
                t=r["tick"]
                api.football_audit_step(-1)
                while j<t:
                    raw=env.step(ids[rs[j]["action"]])[0][0];j+=1
                s=state(raw,game["view"],fs);assert state_hash(s)==r["state_hash"]
                f=read(rs,t,r["usual"])["f"];snap=env.get_state()
                for mode,a in r["arms"].items():
                    base=STRIDE*len(data)
                    record=dict(seed=r["seed"],tick=t,mode=mode,shirt=s["active"],nominal=f["passing"]["shirt"],
                                usual=r["usual"],until=40,first_owner=None)
                    env.set_state(snap)
                    for k,button in enumerate(a["buttons"]):
                        api.football_audit_step(base+k)
                        z=env.step(ids[keys[button]])[0][0]
                        if k<record["until"]:
                            side=int(z["ball_owned_team"]);owner=int(z["ball_owned_player"])
                            if z["game_mode"] or list(z["score"])!=s["score"]:
                                record["until"]=k+1
                            elif side==1 or side==0 and owner!=s["active"]:
                                record.update(until=k+1,first_owner=[side,owner])
                    assert state_hash(state(z,game["view"],fs))==a["end_hash"]
                    data.append(record)
                env.set_state(snap)
        finally:
            env.close();api.football_audit_open(None)
        lines=trace.read_text().splitlines()
    kicks=defaultdict(list)
    for line in lines:
        tag,*fields=line.split()
        if tag not in ("P","T"):continue
        tick,ms,side,shirt=map(int,fields[:4])
        if tick<0 or side!=0:continue
        idx,offset=divmod(tick,STRIDE)
        if idx>=len(data):raise RuntimeError("Out-of-range trace")
        if offset>=min(data[idx]["until"],15) or shirt!=data[idx]["shirt"]:continue
        action=int(fields[4])
        if tag=="P":
            fronts[idx,ms,shirt]=int(fields[7])
        elif int(fields[5])==0 and action in (4,5,6,7,8):
            kicks[idx].append((offset,ms,shirt,action))
    for idx,r in enumerate(data):
        shot=kicks[idx][0] if kicks[idx] else None
        r["kick"]=shot[3] if shot else None
        r["delay"]=shot[0]+1 if shot else None
        r["native_target"]=fronts.get((idx,shot[1],shot[2])) if shot else None
        r["completed"]=r["kick"]==4 and r["first_owner"] is not None and r["first_owner"][0]==0
    save(out,data)


def main(group):
    (DEST/group).mkdir(parents=True,exist_ok=True)
    paths=[Path(p) for p in json.loads((OUT/(group+"-design.json")).read_text())["matches"]]
    remaining=set(paths);active={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        while remaining or active:
            for p in sorted(remaining):
                if len(active)>=3:break
                if (OUT/group/p.name.replace("match-","seed-")).exists():
                    active[pool.submit(audit,(group,p))]=p;remaining.remove(p)
            for f in list(active):
                if f.done():f.result();del active[f]
            if remaining or active:time.sleep(1)
    stats={}
    for mode in ("usual","pass"):
        c=Counter()
        for p in paths:
            for r in json.loads((DEST/group/p.name).read_text()):
                if r["mode"]!=mode:continue
                short=r["kick"]==4;known=short and r["native_target"] is not None
                c.update(n=1,short=short,known=known,matched=known and r["native_target"]==r["nominal"],
                         completed=r["completed"],opponent=r["first_owner"] is not None and r["first_owner"][0]==1)
        stats[mode]=c
    save(DEST/(group+".json"),stats)
    print(group,stats,flush=True)


if __name__=="__main__":main(sys.argv[1])
