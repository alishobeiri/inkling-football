"""Restore each incoming-ball decision and measure the consequences of three approaches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from audit_incoming_defensive_balls import OUT as PARENT
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from incoming_ball_approach import approach
from match_store import load_match,save
from protect_lead_pass import decide
from sampling_protocol import policy_id
from trace_native_concessions import source

OUT=PARENT/"paired-approaches"
MODES=("usual","ease","angle")
HORIZON=100


def files(stage):return sorted(source(stage).glob("match-*.json"))


def scan(path):
    g=load_match(path);rows=g["decisions"];es=[]
    for i,r in enumerate(rows[:-HORIZON]):
        if es and i-es[-1]["tick"]<35:continue
        cue=approach(rows,i)
        if cue:es.append(dict(seed=g["seed"],tick=i,key=r["reply"],**cue))
    return es


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Use observed loose balls in the defensive half, 2–8 m away, whose current trajectory comes within 1.85 m of the active sprinting outfielder in 0.2–0.6s. Require a projected opponent within 6 m. Count the first opening in each 3.5s interval. From exactly the same native state compare the unchanged policy to easing sprint and to steering toward a reachable first touch away from the challenger. Prescribe only the tested opening; resume hosted Inkling immediately after the brief approach. Include failed races, beneficial incumbent actions and restarts. Verify every incumbent state. Evaluate first control, retention, actual shots and goals in ten seconds. Use early training groups to fit a choice rule and independent medium fixtures for testing. No future state is available when selecting an action."))
    f=OUT/(stage+"-positions.json")
    if not f.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            save(f,[e for match in pool.map(scan,files(stage)) for e in match])
    return json.loads(f.read_text())


def intervention(mode,age,s,initial,key,event):
    if age==0:return "R" if mode=="ease" else event["aim"]
    if s["active"]!=initial["active"] or s["score"]!=initial["score"] or s["mode"]!="normal" or s["possession"][0]!=-1:return key
    if mode=="ease" and age<=event["eta"] and key=="r":return "5"
    if mode=="angle" and age<min(3,event["eta"]):return event["aim"]
    return key


def engine(path,stage,*,output=OUT,modes=MODES):
    from defensive_contact_log import ContactLog
    logger=ContactLog()
    from football_loop import state
    g=load_match(path);rs=g["decisions"];fs=g["features"];seed=g["seed"]
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=16384)
    def ask(system,text):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(prompt):return ask(prompt[0]["content"],prompt[1]["content"])
    es={e["tick"]:e for e in json.loads((OUT/(stage+"-positions.json")).read_text()) if e["seed"]==seed}
    reports=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for i in range(max(es)+1):
                if i in es:
                    event=es[i];snap=env.get_state();initial=state(raw,12,fs)
                    assert initial==rs[i]["state"] and event["key"]==rs[i]["reply"]
                    outcomes={}
                    for mode in modes:
                        env.set_state(snap);s=initial;hist=rs[:i].copy();logger.start()
                        controls=[];actions=[];ended=False;open_play=True
                        for j in range(i,i+HORIZON):
                            age=j-i
                            if mode=="usual":k=rs[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s))
                                base=decide(dict(g,decisions=hist),j,choose)
                                if j==i:assert base==event["key"]
                                if mode=="read":
                                    from incoming_ball_approach import SYSTEM,menu
                                    text=menu(hist,i,j,base,event) if not ended else None
                                    k=ask(SYSTEM,text) if text else base
                                else:
                                    k=intervention(mode,age,s,initial,base,event) if not ended else base
                                hist[-1].update(reply=k,action=keys[k])
                            actions.append(k)
                            logger.step(j);obs=env.step(ids[keys[k]])[0][0];s=state(obs,12,fs)
                            if mode=="usual":assert s==rs[j+1]["state"]
                            if s["active"]!=initial["active"] or s["mode"]!="normal" or s["possession"][0]!=-1:ended=True
                            if s["mode"]!="normal" or s["score"]!=initial["score"]:open_play=False
                            if age<30:controls.append(s["possession"] if open_play else [-2,-1])
                            if s["score"]!=initial["score"]:break
                        logger.api.football_audit_open(None)
                        ts=[x.split() for x in logger.path.read_text().splitlines()]
                        shots=[int(t[3]) for t in ts if t[0]=="T" and t[5:7]==["8","0"]]
                        first=next((t for t,p in enumerate(controls) if p[0]!=-1),None)
                        owner=controls[first] if first is not None else [-1,-1]
                        ours=owner==[0,initial["active"]]
                        held=(first is not None and first<10 and ours and len(controls)>=first+7
                              and all(p[0] in (0,-1) for p in controls[first:first+7]))
                        outcomes[mode]=dict(buttons="".join(actions[:8]),first=owner,first_tick=first+1 if first is not None else None,
                                    secured=int(held),own30=sum(p[0]==0 for p in controls),opponent30=sum(p[0]==1 for p in controls),
                                    shots_for=shots.count(0),shots_against=shots.count(1),gf=s["score"][0]-initial["score"][0],
                                    ga=s["score"][1]-initial["score"][1])
                    reports.append(dict(event=event,outcomes=outcomes));env.set_state(snap)
                raw=env.step(ids[rs[i]["action"]])[0][0]
        finally:env.close();logger.api.football_audit_open(None);db.close()
    save(output/stage/path.name.replace("match-","seed-"),dict(records=reports))


def totals(records,selector):
    c=Counter()
    for r in records:
        a=r["outcomes"][selector(r)]
        c.update({k:a[k] for k in ("gf","ga","secured","own30","opponent30","shots_for","shots_against")})
        c.update(before_rival=a["first"][0]==0,changed=a["buttons"]!=r["outcomes"]["usual"]["buttons"],cases=1)
    return c


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);seeds={e["seed"] for e in es}
    ps=[p for p in files(stage) if int(p.stem[6:]) in seeds];records=[]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:records=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(records)==len(es)
    stats={m:totals(records,lambda r:m) for m in MODES}
    save(OUT/(stage+".json"),dict(stats=stats,records=records))
    print(stage,len(records),stats,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=="scan":
        for stage in sys.argv[2:]:print(stage,len(plan(stage)),flush=True)
    else:
        for stage in sys.argv[1:]:run(stage)
