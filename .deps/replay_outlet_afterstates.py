"""Restore each candidate action and measure state value and actual net goals separately."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sqlite3
import sys
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from fit_outlet_continuation import OUT,view
from match_store import load_match,save
from offside_attempt import initial_request
from outlet_value import options,route_features,destination_features
from onside_passing import POWER
from short_pass_projection import ranked_receivers
from shot_preparation import metres
from math import dist
from replay_outlet_value import OUT as OLD,SOURCE,paths as previous,outcomes
from sampling_protocol import policy_id

HISTORY = ("training_early","training_later","development","confirmation","test_new")


def files(stage):
    stage=stage.removeprefix("forms-")
    if stage=="fresh":
        seeds=json.loads((OUT/"fresh-fixtures.json").read_text())["seeds"]
        return [OUT/"fresh-baseline"/f"match-{s}.json" for s in seeds]
    return previous(stage)


def sample(game):
    rows=game["decisions"]
    groups=defaultdict(list)
    last=-100
    for i,row in enumerate(rows[:-100]):
        if i-last<30 or row["reply"] not in ("p","l","h") or not initial_request(rows,i):
            continue
        state=row["state"]
        opts=options(state)
        if len(opts)<2:
            continue
        group="keeper" if state["active"]==0 else "back" if state["ball"][0]<-.32 else "front" if state["ball"][0]>.32 else "middle"
        groups[group].append((i,opts))
        last=i
    rng=Random(game["seed"])
    return dict(sampled for group in groups.values() for sampled in rng.sample(group,min(2,len(group))))


def form_sample(game):
    starts=sample(game)
    if not starts:
        return {}
    # Specify the position and comparison headings from the observation alone.
    rng=Random(game["seed"]+912)
    i=rng.choice(sorted(starts));state=game["decisions"][i]["state"]
    nearby=min(starts[i],key=lambda o:o["length"])
    alternatives=[o for o in starts[i] if o["aim"]!=nearby["aim"]]
    other=rng.choice(alternatives)
    trials=[]
    for o in (nearby,other):
        for key in ("p","l","h"):
            shirt=(o["shirt"] if key=="p" else
                   ranked_receivers(state,o["aim"],6,54.4*POWER[key])[0][1])
            trials.append(dict(shirt=shirt,aim=o["aim"],kick=key,
                length=dist(metres(state["ball"]),metres(state["ours"][shirt]))))
    return {i:trials}


def engine(path,stage):
    api=observer()
    from football_loop import state
    from protect_lead_pass import decide
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    if "passing_target_comparison" in fs:
        from passing_target_comparison import decide
    forms=stage.startswith("forms-")
    full=stage=="fresh" or forms
    if forms:
        starts=form_sample(g)
    elif stage=="fresh":
        starts=sample(g)
    else:
        filename=path.name.replace("match-","seed-")
        reference=json.loads((OLD/stage/filename).read_text())["records"]
        answers={r["tick"]:r["arms"] for r in reference}
        if stage.startswith("keeper"):
            starts={i:options(rows[i]["state"]) for i in answers}
        else:
            origins=json.loads((SOURCE/stage/filename).read_text())["records"]
            starts={r["event"]["tick"]:[dict(opt,buttons=b["buttons"]) for opt,b in zip(r["event"]["options"],r["arms"],strict=True)]
                    for r in origins if r["event"]["tick"] in answers}
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=8192)
    def get(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def ask(msg):
        return get(msg[0]["content"],msg[1]["content"])
    records=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);trace=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            for i in range(max(starts,default=-1)+1):
                if i in starts:
                    initial=state(raw,12,fs)
                    assert initial==rows[i]["state"]
                    snap=env.get_state();result=[]
                    for opt in starts[i]:
                        env.set_state(snap)
                        states=[initial];hist=rows[:i].copy();manual=True
                        assert api.football_audit_open(bytes(trace))==0
                        for age in range(100 if full else 30):
                            s=states[-1];hist.append(dict(frame=i+age,state=s))
                            if "buttons" in opt:
                                k=opt["buttons"][age] if age<len(opt["buttons"]) else decide(dict(g,decisions=hist),i+age,ask)
                            else:
                                manual=(manual and age<16 and s["mode"]=="normal" and s["active"]==initial["active"]
                                        and s["possession"]==initial["possession"])
                                k=(opt.get("kick","p") if age==1 else opt["aim"]) if manual else decide(dict(g,decisions=hist),i+age,ask)
                            hist[-1].update(reply=k,action=keys[k]);api.football_audit_step(i+age)
                            states.append(state(env.step(ids[keys[k]])[0][0],12,fs))
                            if states[-1]["score"]!=initial["score"]:break
                        api.football_audit_open(None)
                        if full:
                            events=[t.split() for t in trace.read_text().splitlines()]
                            for t in events:t[1]=str(int(t[1])-i)
                            y=outcomes(states,events)
                        else:
                            y=next(a for a in answers[i] if a["shirt"]==opt["shirt"] and a["aim"]==opt["aim"])
                        early=states[min(30,len(states)-1)]
                        delta=[early["score"][s]-initial["score"][s] for s in (0,1)]
                        assert not any(delta) or list(delta)==[y["score"],y["concede"]]
                        x=route_features(initial,opt)
                        result.append(dict(shirt=opt["shirt"],aim=opt["aim"],kick=opt.get("kick","p"),x=x,dest=destination_features(initial,opt),
                                           length=opt["length"],early=delta,state=[view(early,s) for s in (0,1)],
                                           y=[y[k] for k in ("score","concede","lose","progress")]))
                    records.append(dict(seed=g["seed"],tick=i,keeper=initial["active"]==0,options=result))
                    env.set_state(snap)
                raw=env.step(ids[rows[i]["action"]])[0][0]
        finally:
            env.close();api.football_audit_open(None);db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");ps=files(stage)
    frozen_json(OUT/"design.json",dict(
        training=list(HISTORY[:3])+["keeper_train"],selection=list(HISTORY[3:])+["keeper_hold"],
        fresh="New medium seeds registered in fresh-fixtures.json. Sample up to two pass opportunities per zone per game without reading outcomes. Restore the identical simulator state for every plausible short ground outlet. Aim, request the pass and hold through release while in control; the same hosted policy takes subsequent actions.",
        candidate="Compare fitting ten-second goal outcomes directly with fitting the seven-second continuation value of the state reached after three seconds, and a blend. Compare ordinary features against within-position receiver differences on development seeds. Use untouched fixtures to compare the frozen score to the prior score and nearest receiver. Report goal events, concessions, calibration, paired uncertainty and keeper results separately."))
    if stage.startswith("forms-"):
        frozen_json(OUT/"pass-types-design.json",dict(
            actions=["short ground","long ground","lob"],rule="Choose one eligible position per match prospectively and compare three pass types on each of two headings. Identify the forecast receiver separately for each type and measure the native outcomes from the same state. Fit on 60 historical fixtures, select on 40 other historical fixtures, then test once on the 40 fresh fixtures. Compare the top pass to nearest-short and to the existing and new short-pass scores."))
    db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try: records=collect(ps,stage,db,OUT,__file__)
    finally:db.db.close()
    print(stage,len(records),sum(len(r["options"]) for r in records),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:
        for stage in sys.argv[1:]:run(stage)
