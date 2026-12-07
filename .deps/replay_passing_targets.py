"""Test each plausible short-pass receiver from exactly the same native decision."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import dist
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import sqlite3
import sys

from audit_short_pass_aim import observer,read_kick
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from offside_attempt import initial_request
from passing_target_comparison import targets
from protect_lead_pass import decide
from review_loft_concessions import origin
from sampling_protocol import policy_id
from shot_preparation import metres
from trace_native_concessions import source,OUT as PARENT

OUT=PARENT/"compare-teammates-before-the-pass"
STAGES=("training_early","training_later","development","confirmation","test_new")


def paths(stage):
    if stage=="focal":
        from render_ground_outlet_shape import PATH
        return [PATH]
    return sorted(source(stage).glob("match-*.json"))


def scan(job):
    stage,path=job;g=load_match(path);rs=g["decisions"]
    groups=defaultdict(list);score_goals=[];exposure=[0,0,0]
    last=-100
    for i,r in enumerate(rs):
        s=r["state"];us,them=s["score"]
        exposure[0 if us==them else 1 if us>them else 2]+=1
        if i and them>rs[i-1]["state"]["score"][1]:
            before=rs[i-1]["state"]["score"]
            score_goals.append(dict(tick=i,score=before,origin=origin(rs,i)["kind"]))
        if i+70>=len(rs) or i-last<30:continue
        if stage=="focal":
            if i!=518:continue
        elif r["reply"] not in ("p","l","h"):continue
        if not initial_request(rs,i):continue
        opts=targets(s)
        if len(opts)<2:continue
        group="back" if s["ball"][0]<-.32 else "midfield" if s["ball"][0]<.32 else "attack"
        groups[group].append(dict(tick=i,seed=g["seed"],shirt=s["active"],score=s["score"],
                                  field=group,base=r["reply"],options=opts))
        last=i
    # At most two per field zone, sampled without consulting what happened.
    rng=Random(g["seed"])
    es=[e for vals in groups.values() for e in rng.sample(vals,min(len(vals),2))]
    return dict(seed=g["seed"],positions=sorted(es,key=lambda e:e["tick"]),exposure=exposure,goals=score_goals)


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Sample up to two distinct pre-pass decisions in each pitch third per archived medium match without using the results. From identical native state aim for one tick, press short pass on the next tick, then hold that direction until release or loss of the original carrier. Hosted Inkling resumes all subsequent actions. Require a real native short kick by our passer, selected target equal to the forecast shirt, actual first controlling teammate that shirt, then one second without opponent control or a stoppage, or an earlier shot from our team. Count unsuccessful turns, missed kicks, wrong shirts, intercepted passes and immediate losses. Keep a separate team retention metric for passes reaching a different teammate. Use two training groups, one tuning group, and two held-out groups of twenty complete fixtures each. On matched states compare the top-rated target to both the nearest teammate and the teammate with the most room now. Count which is right on discordant pairs and report match-cluster uncertainty. Show a strong preference in context only when held-out results support it. Test actual effects of hosted choices separately."))
    file=OUT/(stage+"-positions.json")
    if not file.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:save(file,list(pool.map(scan,[(stage,p) for p in paths(stage)])))
    return json.loads(file.read_text())


def engine(path,stage):
    api=observer()
    from football_loop import state
    g=load_match(path);rs=g["decisions"];features=g["features"];seed=g["seed"]
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=16384)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    plan_=next(v for v in json.loads((OUT/(stage+"-positions.json")).read_text()) if v["seed"]==seed)
    starts={e["tick"]:e for e in plan_["positions"]};results=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);trace=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            for i in range(max(starts)+1):
                if i in starts:
                    initial=state(raw,12,features);e=starts[i];n=initial["active"]
                    assert initial==rs[i]["state"] and targets(initial)==e["options"]
                    snap=env.get_state();arms=[]
                    for opt in e["options"]:
                        env.set_state(snap);s=initial;hist=rs[:i].copy();aim=opt["aim"]
                        ended=False;first=None;arrived=None;space=None;outcome="unresolved";buttons=[]
                        assert api.football_audit_open(bytes(trace))==0
                        for j in range(i,i+65):
                            age=j-i
                            hist.append(dict(frame=j,state=s))
                            if s["active"]!=n or s["possession"]!=[0,n] or s["mode"]!="normal":ended=True
                            if not ended and age<16:k="p" if age==1 else aim
                            else:k=decide(dict(g,decisions=hist),j,choose)
                            hist[-1].update(action=keys[k],reply=k);buttons.append(k);api.football_audit_step(j)
                            s=state(env.step(ids[keys[k]])[0][0],12,features)
                            if s["score"]!=initial["score"] or s["mode"]!="normal":
                                outcome="shot" if s["score"][0]>initial["score"][0] else "stoppage"
                                break
                            team,shirt=s["possession"]
                            if team==1:
                                outcome="lost";break
                            if first is None and team==0 and shirt!=n:
                                first=shirt;arrived=j+1
                                space=min(dist(metres(s["ours"][shirt]),metres(q)) for q,on in zip(s["theirs"],s["theirs_active"]) if on)
                            if arrived is not None and j+1>=arrived+10:
                                outcome="held";break
                        api.football_audit_open(None)
                        kick=read_kick(trace,n)
                        # Goal, restart and loose-ball boundaries can occur inside a native tick.
                        shots=[int(t[1]) for line in trace.read_text().splitlines() if (t:=line.split())[0]=="T"
                               and t[3]=="0" and t[5:7]==["8","0"] and arrived is not None and int(t[1])>=arrived]
                        if shots:outcome="shot"
                        valid=bool(kick and i<=kick["tick"]<i+16 and arrived is not None and kick["tick"]<arrived)
                        selected=bool(kick and kick["tick"]<i+16 and kick["release"]==opt["shirt"])
                        kept=bool(valid and outcome in ("held","shot"))
                        arms.append(dict(shirt=opt["shirt"],aim=aim,kick=kick,selected=selected,first=first,
                                    arrival=arrived,gap_at_receipt=round(space,2) if space is not None else None,
                                    outcome=outcome,team_kept=kept,named_kept=bool(kept and selected and first==opt["shirt"]),
                                    buttons="".join(buttons)))
                    results.append(dict(event=e,arms=arms));env.set_state(snap)
                raw=env.step(ids[rs[i]["action"]])[0][0]
        finally:env.close();api.football_audit_open(None);db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=results))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");plans=plan(stage);seeds={v["seed"] for v in plans if v["positions"]}
    ps=[p for p in paths(stage) if int(p.stem[6:]) in seeds]
    db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect(ps,stage,db,OUT,__file__)
    finally:db.db.close()
    assert len(rs)==sum(len(v["positions"]) for v in plans)
    print(stage,len(rs),sum(len(r["arms"]) for r in rs),flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1:2]==["scan"]:
        for stage in sys.argv[2:]:print(stage,len(plan(stage)),flush=True)
    else:
        for stage in sys.argv[1:]:run(stage)
