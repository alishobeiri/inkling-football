"""Check whether visible player movement identifies torso orientation at pass decisions."""
from concurrent.futures import ProcessPoolExecutor
from math import acos,degrees,hypot
from pathlib import Path
import ctypes
import json
import sys

import numpy as np

from audit_short_pass_aim import OUT as AUDIT
from build_referee_touch_observer import OUT as LIB
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from short_pass_projection import UNIT
from shot_preparation import metres
from trace_native_concessions import source

OUT=AUDIT/"body-at-request"


def angle(x):return degrees(acos(max(-1,min(1,x))))


def category(a):
    return "in front" if a<=60 else "behind" if a>=120 else "side on"


def scan(job):
    stage,path=job;dest=OUT/stage/path.name
    if dest.is_file():return json.loads(dest.read_text())
    lib=LIB.with_name("referee-body-observer")
    sys.path.insert(0,str(lib))
    import _gameplayfootball as native
    assert Path(native.__file__).resolve()==lib/"_gameplayfootball.so"
    from football_loop import state
    api=ctypes.CDLL(native.__file__)
    api.football_audit_pose.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_float)]
    api.football_audit_reset_pose.restype=None
    game=load_match(path);queries={e["request"]:e for e in json.loads((AUDIT/stage/path.name).read_text())}
    records=[]
    if queries:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                api.football_audit_reset_pose();raw=env.reset()[0]
                for i,row in enumerate(game["decisions"][:max(queries)+1]):
                    if i in queries:
                        s=state(raw,12,game["features"]);assert s==row["state"]
                        e=queries[i];n=s["active"];target=e["estimate"];pose=(ctypes.c_float*3)()
                        valid=api.football_audit_pose(0,n,target,pose)
                        assert valid
                        x,y=metres(s["ours"][n]);tx,ty=metres(s["ours"][target])
                        dx,dy=tx-x,ty-y;length=max(.001,hypot(dx,dy));dx/=length;dy/=length
                        u,v=metres(s["ours_direction"][n]);speed=hypot(u,v)
                        motion=angle((u*dx+v*dy)/speed) if speed else None
                        hx,hy=UNIT[e["aim"]]
                        records.append(dict(seed=e["seed"],tick=i,target=target,body=angle(pose[0]),
                                            native_motion=angle(pose[1]),raw_motion=motion,held_aim=angle(hx*dx+hy*dy),
                                            speed=speed,native_speed=pose[2]))
                    raw=env.step(ids[keys[row["reply"]]])[0][0]
            finally:
                api.football_audit_reset_pose();env.close()
    save(dest,records)
    return records


def report(rs):
    def one(field,data):
        correct=sum(category(r["body"])==category(r[field]) for r in data)
        flagged=[r for r in data if category(r[field])=="behind"]
        return dict(cases=len(data),same_category=correct,claimed_behind=len(flagged),
                    correct_behind=sum(category(r["body"])=="behind" for r in flagged),
                    median_angle_error=float(np.median([abs(r["body"]-r[field]) for r in data])) if data else None)
    moving=[r for r in rs if r["speed"]>=.20]
    return dict(requests=len(rs),moving=len(moving),
                movement=one("raw_motion",moving),held_button=one("held_aim",moving),
                all_behind=sum(category(r["body"])=="behind" for r in rs),
                measured_motion_agreement=float(np.median([abs(r["raw_motion"]-r["native_motion"]) for r in moving])))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Before each previously identified own-half short-pass request, query the local engine for the controlled player's torso direction relative to the teammate Inkling's existing directional heuristic predicts. This read-only native angle is an evaluation label. Compare it with the raw movement bearing and with the held aim on the same decisions. Report movement when measured displacement speed is at least 0.20 m per tick. Classify a target within 60 degrees of facing as in front, beyond 120 degrees as behind, and all others as side on. Compare within two separate medium cohorts."))
    all_rows=[]
    for stage in ("official","test_new"):
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows=[r for match in pool.map(scan,[(stage,p) for p in sorted(source(stage).glob("match-*.json"))]) for r in match]
        all_rows.extend(rows)
    stats=report(all_rows)
    assert stats["measured_motion_agreement"]<8
    save(OUT/"comparison.json",stats);print(stats,flush=True)


if __name__=="__main__":main()
