"""Replay the same first touch with more time to turn before a short pass."""
from math import acos,degrees
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sys

from build_referee_touch_observer import OUT as LIB
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import OUT,setup
from match_store import load_match,save
from render_ground_outlet_shape import PATH


def run():
    lib=LIB.with_name("referee-body-observer")
    sys.path.insert(0,str(lib))
    import _gameplayfootball as native
    assert Path(native.__file__).resolve()==lib/"_gameplayfootball.so"
    from football_loop import state
    game=load_match(PATH);api=ctypes.CDLL(native.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p];api.football_audit_step.argtypes=[ctypes.c_int]
    report=[]
    frozen_json(OUT/"turn-timing-design.json",dict(method="Restore the identical native first-touch state at tick 518. Choose the same diagonal towards number 5, then press short pass after one through eight ticks, keeping that diagonal while the original outfielder is controlled. Record if the passer still had possession when the tap was due, the true release target, body angle to number 5 at contact and who played the next touch. This is a timing intervention on one play; players, rivals and the ball keep moving during the wait."))
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,PATH)
        try:
            raw=env.reset()[0]
            for r in game["decisions"][:518]:raw=env.step(ids[r["action"]])[0][0]
            initial=state(raw,12,game["features"]);assert initial==game["decisions"][518]["state"]
            snapshot=env.get_state()
            for wait in range(1,9):
                env.set_state(snapshot);s=initial;f=Path(tmp)/str(wait)
                assert api.football_audit_open(bytes(f))==0
                tapped=False
                for i in range(518,569):
                    if i==518+wait and s["active"]==6 and s["possession"]==[0,6]:
                        k="p";tapped=True
                    else:k="9" if s["active"]==6 and s["mode"]=="normal" else "5"
                    api.football_audit_step(i)
                    raw=env.step(ids[keys[k]])[0][0];s=state(raw,12,game["features"])
                api.football_audit_open(None)
                logs=[x.split() for x in f.read_text().splitlines()]
                kicks=[x for x in logs if x[0]=="P" and x[3:6]==["0","6","4"]]
                result=dict(wait=wait,tapped=tapped,kick=None,next_touch=None)
                if kicks:
                    p=kicks[0]
                    angles={int(x[5]):round(degrees(acos(max(-1,min(1,float(x[6]))))),1) for x in logs
                            if x[0]=="B" and x[1:5]==p[1:5]}
                    result["kick"]=dict(tick=int(p[1]),target=int(p[8]),angle_to_5=angles[5],angle_to_4=angles[4])
                    t=next((x for x in logs if x[0]=="T" and int(x[2])>int(p[2]) and x[3:5]!=["0","6"]),None)
                    if t:result["next_touch"]=dict(tick=int(t[1]),team=int(t[3]),shirt=int(t[4]))
                report.append(result)
        finally:env.close();api.football_audit_open(None)
    save(OUT/"turn-timing.json",report);print(report,flush=True)


if __name__=="__main__":run()
