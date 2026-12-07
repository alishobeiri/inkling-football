"""Replay both decisions and check who actually received the attempted two-touch outlets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from attribute_native_offside_touches import LIB
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match,save
from test_two_touch_receivers import OUT,QUAL


def check(path,hold_heading=False):
    seed=int(path.stem[5:]);cases=json.loads(path.read_text())["records"]
    cases=[r for r in cases if r["trace"].get("short_chosen")]
    memory=path.parent.name=="remembered"
    dest=OUT/("native-remembered" if memory else "hold-heading" if hold_heading else "native")/path.name
    if dest.exists():
        stored=json.loads(dest.read_text())
        if all(r.get("checked_heading_at_release") for r in stored):return stored
    if not cases:
        save(dest,[]);return []
    observer=LIB.with_name("referee-pass-observer")
    sys.path.insert(0,str(observer))
    import _gameplayfootball
    if Path(_gameplayfootball.__file__).resolve()!=observer/"_gameplayfootball.so":
        raise RuntimeError("The pass contact observer must be loaded before the simulator")
    from football_loop import state
    api=ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p];api.football_audit_step.argtypes=[ctypes.c_int]
    source=QUAL/("first" if seed<18965 else "second")/"usual"/f"match-{seed}.json"
    g=load_match(source);rows=g["decisions"];records=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        log=Path(tmp)/"touches";assert api.football_audit_open(bytes(log))==0
        env,keys,ids=setup(g,source)
        try:
            raw=env.reset()[0];j=0
            for index,r in enumerate(sorted(cases,key=lambda c:c["tick"])):
                t=r["tick"];api.football_audit_step(-1)
                while j<t:raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                start=state(raw,g["view"],g["features"]);assert start==rows[t]["state"]
                checkpoint=env.get_state();arm=r["arms"]["remembered" if memory else "two_touch"];buttons=arm["buttons"]
                assert buttons[1]=="p"
                record=dict(seed=seed,tick=t,passer=start["active"],target=r["offer"]["receiver"],
                            first_owner=None,stop=40,contact=None,engine_target=None,checked_kicked_touch=True,
                            checked_heading_at_release=True,held_interventions=0)
                obs=raw;applied=[];can_hold=True
                for k,key in enumerate(buttons[:40] if hold_heading else buttons):
                    if k>=2:
                        can_hold=(can_hold and int(obs["ball_owned_team"])==0
                                  and int(obs["ball_owned_player"])==record["passer"]
                                  and int(obs["active"])==record["passer"] and int(obs["game_mode"])==0)
                    if hold_heading and can_hold and 2<=k<=8 and key!=r["offer"]["aim"]:
                        key=r["offer"]["aim"];record["held_interventions"]+=1
                    applied.append(key)
                    api.football_audit_step(index*200+k)
                    obs=env.step(ids[keys[key]])[0][0]
                    if k<record["stop"]:
                        side=int(obs["ball_owned_team"]);n=int(obs["ball_owned_player"])
                        if list(obs["score"])!=start["score"] or int(obs["game_mode"]):record["stop"]=k+1
                        elif side==1 or side==0 and n!=record["passer"]:
                            record.update(first_owner=[side,n],stop=k+1)
                record["applied"]=applied[:16]
                record["aim"]=r["offer"]["aim"]
                if not hold_heading:assert state_hash(state(obs,g["view"],g["features"]))==arm["end_hash"]
                env.set_state(checkpoint);records.append(record)
        finally:
            env.close();api.football_audit_open(None)
        targets={}
        for line in log.read_text().splitlines():
            tag,*parts=line.split()
            if tag not in ("P","T"):continue
            tick,ms,side,n,fn=map(int,parts[:5])
            if tick<0 or side!=0:continue
            if tag=="P":
                targets[tick,ms,side,n]=list(map(int,parts[5:8]));continue
            if int(parts[5])!=0 or fn not in (4,5,6,7,8):continue
            idx,k=divmod(tick,200);r=records[idx]
            if 1<=k<min(r["stop"],16) and n==r["passer"] and r["contact"] is None:
                native=targets.get((tick,ms,side,n))
                heading=next((button for button in reversed(r["applied"][:k+1]) if button in "12346789"),r["aim"])
                r.update(contact=fn,engine_target=native[-1] if native else None,native_targets=native,
                         contact_after_ticks=k,heading_still_aimed=heading==r["aim"])
    save(dest,records)
    return records


def hold(path):return check(path,True)


if __name__=="__main__":
    if "--compare-heading" in sys.argv:
        from compare_clean_defenses import frozen_json
        from itertools import chain
        frozen_json(OUT/"heading-probe-design.json",dict(method="For every actually chosen second-touch pass, replay "
             "the identical snapshot and the first two buttons. Compare the recorded branch with maintaining the chosen "
             "heading for at most seven more ticks while the same player visibly controls the ball. Resume the recorded "
             "buttons after release. Measure only physical ball contact and the first other owner within four seconds. "
             "This isolates the input mechanic; no match results are inferred."))
        (OUT/"hold-heading").mkdir(exist_ok=True)
        ps=sorted((OUT/"forks").glob("seed-*.json"));assert len(ps)==40
        with ProcessPoolExecutor(max_workers=3) as pool:
            arms={m:list(chain.from_iterable(pool.map(f,ps))) for m,f in (("recorded",check),("held",hold))}
        stats={}
        for m,rs in arms.items():
            c=Counter()
            for r in rs:
                actual=r["contact"]==4;seq=r.get("native_targets")
                c.update(n=1,changed=r["held_interventions"]>0,actual_short=actual,
                         heading_held_at_contact=actual and r["heading_still_aimed"],
                         initial_matches=actual and bool(seq) and seq[0]==r["target"],
                         engine_target_matches=actual and r["engine_target"]==r["target"],
                         teammate=actual and r["first_owner"] is not None and r["first_owner"][0]==0,
                         named_teammate=actual and r["first_owner"]==[0,r["target"]])
            stats[m]=c
        save(OUT/"heading-probe.json",dict(stats=stats,arms=arms));print(stats,flush=True)
        sys.exit(0)
    dest=OUT/"native";dest.mkdir(exist_ok=True)
    pending={p.stem.replace("match-","seed-") for group in ("first","second") for p in (QUAL/group/"usual").glob("match-*.json")}
    with ProcessPoolExecutor(max_workers=3) as pool:
        while pending:
            ready=[OUT/"forks"/(key+".json") for key in sorted(pending) if (OUT/"forks"/(key+".json")).is_file()]
            if ready:
                list(pool.map(check,ready));pending.difference_update(p.stem for p in ready)
            elif pending:time.sleep(3)
    records=[r for p in dest.glob("seed-*.json") for r in json.loads(p.read_text())]
    c=Counter()
    for r in records:
        real=r["contact"]==4
        c.update(offered_and_pressed=1,actual_short=real,native_target_matched=real and r["engine_target"]==r["target"],
                 intended_teammate_first=real and r["first_owner"]==[0,r["target"]],
                 any_teammate_first=real and r["first_owner"] is not None and r["first_owner"][0]==0)
    save(OUT/"physical-contacts.json",dict(stats=c,records=records));print(c,flush=True)
