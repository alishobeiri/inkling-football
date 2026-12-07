"""Isolate what our selected defender can still do after the likely free-kick receiver controls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from observe_marked_restarts import covered
from passing_targets import held_key
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction
from verify_restart_recipient import BASE, OUT, PARENT


def move(s, runner, mode):
    pos=projected(s,"ours",s["active"],2)
    x,y=projected(s,"theirs",runner,3)
    depth=2.8 if mode=="screen" else .4
    length=max(.01,hypot(x+54.4,y))
    point=(x-depth*(x+54.4)/length,y-depth*y/length)
    gap=dist(pos,point)
    held=held_key(s)
    if gap<1.1:
        return "x" if held else "5"
    aim=direction(point,pos)
    if aim!=held:
        return aim
    return "r" if gap>3.5 and "sprint" not in s["sticky"] else "5"


def replay(job):
    path,cases=job
    dest=OUT/"after-receipt"/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    api=observer()
    from football_loop import state
    game=load_match(path);rows=game["decisions"];fs=game["features"]
    starts={r["first"]:r for r in cases if r["first"]+50<len(rows) and rows[r["first"]]["state"]["active"]!=0}
    results=[]
    if not starts:
        save(dest,results)
        return results
    with simulator_slot(), TemporaryDirectory() as folder:
        trace=Path(folder)/"touches"
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows[:max(starts)+1]):
                if i in starts:
                    s=row["state"];n=s["active"];runner=starts[i]["runner"]
                    assert state(raw,game["view"],fs)==s and s["possession"]==[1,runner]
                    snap=env.get_state();arms={}
                    for mode in ("usual","screen","challenge"):
                        env.set_state(snap)
                        assert api.football_audit_open(bytes(trace))==0
                        alive=True;begun=True;changed=0;z=s;regain=False;stop=50;goals=[0,0]
                        for j in range(50):
                            key=rows[i+j]["reply"]
                            begun=begun and z["active"]==n and z["possession"]==[1,runner] and alive
                            if j<10 and mode!="usual" and begun:
                                key=move(z,runner,mode)
                            changed+=key!=rows[i+j]["reply"]
                            api.football_audit_step(j)
                            obs=env.step(ids[keys[key]])[0][0]
                            z=state(obs,game["view"],fs)
                            if mode=="usual":
                                assert z==rows[i+j+1]["state"]
                            if alive:
                                regain=z["possession"][0]==0 and z["score"]==s["score"] and z["mode"]=="normal"
                                if regain or z["score"]!=s["score"] or z["mode"]!="normal":
                                    alive=False;stop=j+1
                                    goals=[a-b for a,b in zip(z["score"],s["score"])]
                        api.football_audit_open(None)
                        shots=[]
                        for line in trace.read_text().splitlines():
                            if line.startswith("T "):
                                tick,ms,side,k,act,kind=map(int,line.split()[1:])
                                if tick<stop and side==1 and act==8 and kind==0:
                                    shots.append(tick)
                        arms[mode]=dict(changed_inputs=changed,opponent_shot=bool(shots),regain=regain,goals=goals)
                    env.set_state(snap)
                    results.append(dict(seed=game["seed"],tick=i,runner=runner,shirt=n,
                                        marked=covered(s,runner),gap=round(dist(metres(s["ours"][n]),
                                            metres(s["theirs"][runner])),1),arms=arms))
                raw=env.step(ids[row["action"]])[0][0]
        finally:
            api.football_audit_open(None);env.close()
    save(dest,results)
    return results


if __name__=="__main__":
    (OUT/"after-receipt").mkdir(exist_ok=True)
    sources={**{p.stem:p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")},
             **{p.stem:p for p in (PARENT/"development/usual").glob("match-*.json")}}
    groups=json.loads((OUT/"shots-after-receipt.json").read_text());report={}
    for group,data in groups.items():
        cases=data["cases"]
        jobs=[(sources[f"match-{seed}"],[e for e in cases if e["seed"]==seed]) for seed in sorted({e["seed"] for e in cases})]
        with ProcessPoolExecutor(max_workers=3) as pool:
            records=[r for a in pool.map(replay,jobs) for r in a]
        counts={}
        for r in records:
            for m,a in r["arms"].items():
                for kind in ["all","covered" if r["marked"] else "uncovered"]:
                    counts.setdefault(kind,{}).setdefault(m,Counter()).update(starts=1,
                        changed=a["changed_inputs"]>0,shots=a["opponent_shot"],regains=a["regain"],conceded=a["goals"][1])
        report[group]=counts;print(group,counts,flush=True)
    save(OUT/"after-receipt.json",report)
