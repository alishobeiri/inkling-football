"""Replay a safe-outlet alternative on high-risk pass requests selected before their outcomes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import numpy as np

from audit_short_pass_aim import observer
from calibrate_native_pass_targets import OUT as CALIBRATION,dist,geometry
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from offside_attempt import initial_request
from offside_guard import onside_outlet
from onside_passing import POWER,margin
from passing_targets import held_key,receivers
from protected_pass import turn
from verify_restart_recipient import BASE,OUT as STUDY,PARENT

OUT=STUDY/"reroute-before-offside"


def openings(path):
    g=load_match(path);rows=g["decisions"]
    selected=[]
    with np.load(CALIBRATION/"target-estimator.npz") as model:
        for i,r in enumerate(rows[:-80]):
            k=r["reply"];s=r["state"]
            if k not in POWER or not s["active"] or not held_key(s) or not initial_request(rows,i):
                continue
            x,mask,_,_=geometry(rows,i,k)
            z=np.clip((x-model["mean"])/model["scale"],-7,7)
            probabilities=dist(z[None,:,:],mask[None,:],model["w"])[0]
            risk=sum(probabilities[j] for j,on in enumerate(mask) if on and margin(s,j)>0)
            if risk<=0:
                selected.append(dict(tick=i,risk=0))
                continue
            safe=onside_outlet(s,receivers(s,rows[i-1]["state"] if i else None))
            if safe and safe[1]==held_key(s):
                safe=None
            carry=turn(s)
            selected.append(dict(tick=i,risk=float(risk),aim=safe[1] if safe else None,
                outlet=safe[2] if safe else None,carry=carry))
    return selected


def test(job):
    path,case=job
    api=observer()
    from football_loop import state
    g=load_match(path);rows=g["decisions"];i=case["tick"];s=rows[i]["state"];n=s["active"];arms={}
    with TemporaryDirectory() as folder,simulator_slot():
        trace=Path(folder)/"touches"
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in rows[:i]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,g["view"],g["features"])==s
            snap=env.get_state()
            for mode in ("usual","outlet","carry"):
                env.set_state(snap);z=s;cont=True;first=None;steps=0
                assert api.football_audit_open(bytes(trace))==0
                for j in range(80):
                    key=rows[i+j]["reply"]
                    cont=cont and z["active"]==n and z["possession"] in ([0,n],[-1,-1]) and z["score"]==s["score"] and z["mode"]=="normal"
                    if cont and mode=="outlet" and j<7:
                        key="p" if j==2 else case["aim"]
                    if cont and mode=="carry" and j<6:
                        key=case["carry"]
                    steps+=key!=rows[i+j]["reply"]
                    api.football_audit_step(j)
                    obs=env.step(ids[keys[key]])[0][0];z=state(obs,g["view"],g["features"])
                    if mode=="usual":
                        assert z==rows[i+j+1]["state"]
                    if first is None:
                        if z["score"]!=s["score"] or z["mode"]!="normal":
                            first=[j+1,"stoppage"]
                        elif z["possession"][0]>=0 and z["possession"]!=[0,n]:
                            first=[j+1,*z["possession"]]
                api.football_audit_open(None)
                offside=False;first_kick=None
                for line in trace.read_text().splitlines():
                    if line.startswith("W "):
                        tick,ms,side,*rest=map(int,line.split()[1:]);offside|=side==0 and tick<=50
                    if line.startswith("T ") and first_kick is None:
                        tick,ms,side,shirt,act,kind=map(int,line.split()[1:])
                        if side==0 and shirt==n and kind==0 and act in (4,5,6) and tick<20:
                            first_kick=act
                arms[mode]=dict(steps=steps,first=first,offside_5s=offside,kick=first_kick,
                    goals=[a-b for a,b in zip(z["score"],s["score"])])
        finally:
            api.football_audit_open(None);env.close()
    return dict(seed=g["seed"],**case,arms=arms)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    groups={"source":sorted(p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")),
            "independent":sorted((PARENT/"development/usual").glob("match-*.json"))}
    frozen_json(OUT/"design.json",dict(sources={g:list(map(str,ps)) for g,ps in groups.items()},method=
        "Pure native simulator intervention. Sample at most one initial pass request per match with a "
        "visible safe outlet, an alternate heading and projected offside-target probability in the top "
        "10 percent of all source requests. Compare archived buttons, two ticks of new heading then short "
        "pass and four ticks of follow-through, or six ticks of carrying into space. Resume archived inputs "
        "afterward. Count native offside whistles in five seconds, first ownership within eight seconds, "
        "whether a short pass was physically kicked and eight-second goals. No live policy is implied."))
    for name,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            spells=list(pool.map(openings,paths))
        if name=="source":
            cut=float(np.quantile([r["risk"] for rs in spells for r in rs],.9))
        jobs=[]
        for path,rs in zip(paths,spells):
            eligible=[r for r in rs if r["risk"]>=cut and r.get("aim") and r["carry"] and r["risk"]>0]
            if eligible:
                jobs.append((path,Random(8035+int(path.stem[6:])).choice(eligible)))
        with ProcessPoolExecutor(max_workers=3) as pool:
            cases=list(pool.map(test,jobs))
        stats={}
        for c in cases:
            for m,a in c["arms"].items():
                first=a["first"]
                stats.setdefault(m,Counter()).update(n=1,changed=a["steps"]>0,offsides=a["offside_5s"],
                    teammate=bool(first and first[1]==0),intended_outlet=bool(first and first[1:]==[0,c["outlet"]]),
                    opponent=bool(first and first[1]==1),short_kicks=a["kick"]==4,
                    goals_for=a["goals"][0],goals_against=a["goals"][1])
        save(OUT/(name+".json"),dict(cut=cut,stats=stats,cases=cases))
        print(name,cut,stats,flush=True)
