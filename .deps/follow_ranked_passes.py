"""Measure what happens after the safe first touch on both displayed passing routes."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
import sys
from audit_short_pass_aim import observer,read_kick
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from passing_target_comparison import opening
from protect_lead_pass import decide
from replay_passing_targets import OUT as PARENT,paths
from sampling_protocol import policy_id

OUT=PARENT/"next-ten-seconds"


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="For every held-out position where the new own-half comparison would actually appear, restore all three branches: the original player's decisions and each displayed direction followed by a ground pass. Reproduce the original short counterfactual's buttons and actual native short contact, then continue with hosted Inkling to the next goal or ten seconds. Count actual shots, goals and controlled progress into the attacking half. Keep the reviewed video separate."))
    file=OUT/(stage+"-positions.json")
    if not file.exists():
        cfg=json.loads((PARENT/"frozen-ranking.json").read_text());jobs=[]
        for p in paths(stage):
            records=json.loads((PARENT/stage/p.name.replace("match-","seed-")).read_text())["records"]
            g=load_match(p)
            for r in records:
                e=r["event"];pair=opening(g["decisions"],e["tick"],e["base"],cfg)
                if not pair:continue
                two=list(pair[1]["options"].values())
                jobs.append(dict(seed=g["seed"],tick=e["tick"],arms={m:next(v for v in r["arms"] if v["shirt"]==n)
                                        for m,n in zip(("higher","alternative"),two)}))
        save(file,jobs)
    return json.loads(file.read_text())


def engine(path,stage):
    api=observer()
    from football_loop import state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    starts={v["tick"]:v for v in json.loads((OUT/(stage+"-positions.json")).read_text()) if v["seed"]==seed}
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=16384)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    cases=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);trace=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            for i in range(max(starts)+1):
                if i in starts:
                    e=starts[i];initial=state(raw,12,fs);assert initial==rows[i]["state"]
                    snap=env.get_state();outcomes={}
                    for arm in ("usual","higher","alternative"):
                        env.set_state(snap);s=initial;hist=rows[:i].copy();attacked=False;onward=None;nominal=min(i+100,len(rows))
                        assert api.football_audit_open(bytes(trace))==0
                        forced=e["arms"][arm]["buttons"] if arm!="usual" else ""
                        for j in range(i,nominal):
                            age=j-i
                            if arm=="usual":k=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s));k=forced[age] if age<len(forced) else decide(dict(g,decisions=hist),j,choose)
                                hist[-1].update(action=keys[k],reply=k)
                            api.football_audit_step(j);s=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if arm=="usual":assert s==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            if arm!="usual" and age+1==len(forced) and e["arms"][arm]["outcome"]=="lost":assert s["possession"][0]==1
                            if s["mode"]=="normal" and s["ball"][0]>0 and s["possession"][0]==0:attacked=True
                            if s["score"]!=initial["score"]:break
                        api.football_audit_open(None)
                        events=[line.split() for line in trace.read_text().splitlines()]
                        shots=[int(t[3]) for t in events if t[0]=="T" and t[5:7]==["8","0"]]
                        if arm!="usual":
                            old=e["arms"][arm]
                            if old["kick"]:
                                assert read_kick(trace,initial["active"])==old["kick"]
                            if old["arrival"] is not None:
                                onward=next((dict(tick=int(t[1]),type=int(t[5])) for t in events if t[0]=="T" and t[3]=="0"
                                             and int(t[4])==old["first"] and int(t[1])>=old["arrival"] and t[6]=="0" and t[5] in ("4","5","6","8")),None)
                        outcomes[arm]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                                    shots_for=shots.count(0),shots_against=shots.count(1),attacking_half=int(attacked),onward=onward)
                    cases.append(dict(seed=seed,tick=i,outcomes=outcomes));env.set_state(snap)
                raw=env.step(ids[rows[i]["action"]])[0][0]
        finally:env.close();db.close();api.football_audit_open(None)
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=cases))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);seeds={e["seed"] for e in es}
    ps=[p for p in paths(stage) if int(p.stem[6:]) in seeds];rs=[]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(es)==len(rs)
    sums={m:{k:sum(r["outcomes"][m][k] for r in rs) for k in ("gf","ga","shots_for","shots_against","attacking_half")}
            for m in ("usual","higher","alternative")}
    save(OUT/(stage+".json"),dict(cases=len(rs),sums=sums,records=rs));print(stage,len(rs),sums,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:
        for stage in sys.argv[1:]:run(stage)
