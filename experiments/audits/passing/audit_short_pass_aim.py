"""Measure what keeping the pre-pass heading does to the engine's short-pass target."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sys

from build_referee_touch_observer import OUT as LIB
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import OUT as FULL, files as prior_files, setup
from match_store import load_match,save
from offside_attempt import initial_request
from passing_targets import held_key,receivers,receiver_on_heading
from trace_native_concessions import source

OUT=FULL.parent/"defensive-short-pass-aim"


def observer():
    lib=LIB.with_name("referee-pass-observer")
    sys.path.insert(0,str(lib))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve()==lib/"_gameplayfootball.so"
    api=ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    return api


def read_kick(trace,shirt):
    attempts={}
    for line in trace.read_text().splitlines():
        tag,*v=line.split()
        tick,ms,team,n,fn=map(int,v[:5])
        if team or n!=shirt:
            continue
        if tag=="P" and fn==4:
            attempts[ms]=dict(tick=tick,initial=int(v[5]),refined=int(v[6]),release=int(v[7]))
        if tag=="T" and fn==4 and v[5]=="0" and ms in attempts:
            return attempts[ms]


def release(env,api,trace,snap,initial,game,i,keys,ids,buttons,mode,aim):
    from football_loop import state
    env.set_state(snap)
    assert api.football_audit_open(bytes(trace))==0
    history=[]
    try:
        s=initial
        for j in range(i,min(len(buttons),i+16)):
            if s["active"]!=initial["active"] or s["mode"]!="normal" or s["score"]!=initial["score"] or s["possession"][0]==1:
                break
            k=buttons[j] if mode=="usual" or j==i else aim
            history.append(k)
            api.football_audit_step(j)
            raw,_,done,_=env.step(ids[keys[k]])
            s=state(raw[0],12,game["features"])
            if done:break
    finally:
        api.football_audit_open(None)
    return dict(buttons=history,kick=read_kick(trace,initial["active"]))


def scan(job):
    stage,path=job
    dst=OUT/stage/path.name
    if dst.exists():
        return json.loads(dst.read_text())
    api=observer()
    from football_loop import state
    game=load_match(path);seed=game["seed"];rows=game["decisions"]
    buttons=[r["reply"] for r in rows]
    focal=stage=="focal"
    if focal:
        rec=json.loads((FULL/"confirmation/seed-17182.json").read_text())["records"][0]
        buttons=list(rec["actions"])
        times=[519]
    else:
        times=[i for i,row in enumerate(rows) if row["reply"]=="p" and row["state"]["active"] and
               row["state"]["ball"][0]<0 and held_key(row["state"]) and initial_request(rows,i)]
    episodes=[]
    if times:
        with TemporaryDirectory() as tmp,simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];last=None
                for i in range(max(times)+1):
                    if i in times:
                        s=state(raw,12,game["features"])
                        if not focal:assert s==rows[i]["state"]
                        previous=last if focal else rows[i-1]["state"] if i else None
                        aim=held_key(s)
                        target=receiver_on_heading(*receivers(s,previous),aim,.16)[0]
                        snap=env.get_state()
                        arms={arm:release(env,api,Path(tmp)/arm,snap,s,game,i,keys,ids,buttons,arm,aim)
                              for arm in ("usual","hold")}
                        episodes.append(dict(seed=seed,request=i,shirt=s["active"],aim=aim,estimate=target,arms=arms))
                        env.set_state(snap)
                    if focal:last=state(raw,12,game["features"])
                    raw=env.step(ids[keys[buttons[i]]])[0][0]
            finally:env.close()
    save(dst,episodes)
    return episodes


def main():
    groups={"focal":[p for p in prior_files("confirmation") if p.stem=="match-17182"]}
    for name in ("development","confirmation","official","test_new"):
        groups[name]=sorted(source(name).glob("match-*.json"))
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in v] for k,v in groups.items()},
        method="On the observed short-pass button in our own half, record the estimated shirt and restore the identical native state twice. Compare the actual archived buttons with keeping that heading for up to 15 further ticks while still controlling the same player in the same phase. Count an actual native short-pass contact and its selected shirt, including attempts that produce no kick. The held buttons are a mechanical diagnostic. Test an Inkling-chosen action separately before considering any match change."))
    report={}
    for stage,paths in groups.items():
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            episodes=[e for match in pool.map(scan,[(stage,p) for p in paths]) for e in match]
        counts={}
        for arm in ("usual","hold"):
            c=Counter()
            for e in episodes:
                kick=e["arms"][arm]["kick"]
                c.update(requests=1,kicks=int(bool(kick)),target_matches=int(bool(kick and kick["release"]==e["estimate"])))
            counts[arm]=c
        report[stage]=counts
        print(stage,counts,episodes if stage=="focal" else "",flush=True)
    save(OUT/"mechanics.json",report)


if __name__=="__main__":
    main()
