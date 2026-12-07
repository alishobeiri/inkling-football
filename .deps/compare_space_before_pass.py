"""Compare passing now with taking one extra touch when protecting a lead."""
from collections import Counter
from functools import lru_cache
from math import dist
from pathlib import Path
from random import Random
import json
import os
import shutil
import sqlite3
import sys

from branch_return_run import collect
from compare_box_receiver_handoffs import source_paths
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_regain_first_headings import OUT as PARENT, player as previous, run
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from sampling_protocol import policy_id
from space_before_pass import SYSTEM, choice
from shot_preparation import metres

OUT=PARENT/"space-before-passing"
SEEDS={"development":list(range(17885,17905)),"confirmation":list(range(17905,17925))}
MODES=("usual","carry","wait")
HORIZON=300
PLACE_TRIAL=os.environ.get("PASS_CARRY_RECEIVER_PLACES")=="1"
if PLACE_TRIAL:
    from pass_receiver_place_cue import SYSTEM
    OUT=OUT/"receiver-place"
    SEEDS={"development":list(range(17925,17945)),"confirmation":list(range(17945,17965))}
    MODES=("usual","geometry","player_place")


def player(mode):
    base=previous("space")
    if mode=="usual":
        return base
    target=OUT/"players"/mode
    target.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((base/"features.json").read_text())
    cfg["passing_target_comparison"].update(space_before_pass="carry" if PLACE_TRIAL else mode,space_before_pass_system=SYSTEM)
    if mode=="player_place":
        cfg["passing_target_comparison"]["space_before_pass_places"]=True
    frozen_json(target/"features.json",cfg)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (target/name).exists():
            shutil.copyfile(base/name,target/name)
        assert (target/name).read_bytes()==(base/name).read_bytes()
    return target


def design():
    OUT.mkdir(exist_ok=True,parents=True)
    if PLACE_TRIAL:
        frozen_json(OUT/"design.json",dict(seeds=SEEDS,system=SYSTEM,sources=list(map(str,source_paths())),
            method="Use the same 27 archived eligible pass decisions in two pass-or-carry contexts. Both use the "
            "same bounded deliberative policy, available actions, opening geometry and continuation. Only the "
            "second shows the carrier's current role and location and the receiver's role and projected location. "
            "Compare with the incumbent in 30-second paired replays. An arm that changes four or more opening "
            "buttons proceeds to full matched medium games on unused seeds. Require a strict gain in clean wins or "
            "goals conceded without fewer wins or clean wins, extra goals against, or losing over 10% of our goals. "
            "Repeat on 20 further seeds and qualify on 20 official medium clean wins before hard."))
        for mode in MODES:
            player(mode)
        return
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,system=SYSTEM,sources=list(map(str,source_paths())),
        method="Before inspecting counterfactual outcomes, pick one eligible spell uniformly per archived medium "
        "game using only the incumbent action and visible pre-pass geometry. Compare the incumbent with a choice "
        "of carrying into space or a choice of releasing direction while waiting for support. Following a changed "
        "opening, Inkling can reconsider its pass for up to 0.6 seconds. Compare 30-second goals, first loss "
        "or restart, and time spent in continuous team possession. Verify saved native states. Take each variant "
        "that changed at least four of the sampled openings into paired full matches. To advance to confirmation "
        "and then official qualification, require fewer goals conceded or more clean wins, no lost wins or clean "
        "wins, no additional conceded goals, and at least 90 percent of reference scoring. Hard requires 20/20 "
        "clean wins on the official medium qualification."))
    for mode in MODES:
        player(mode)


def sample(rows,seed):
    events=[]
    for i,row in enumerate(rows[:-HORIZON]):
        if row.get("target_comparison") or (events and i-events[-1]<20):
            continue
        if choice(rows,i,row["reply"],"carry"):
            events.append(i)
    return Random(33871+seed).choice(events) if events else None


def engine(path,group,*,sample_event=sample,output=OUT,modes=MODES,policy=player,phase_tag="space_before_pass",
           receipt_metrics=False,intervention=None,defensive_metrics=False,keeper_metrics=False,
           delayed_modes=(),control_metrics=False,counter_metrics=False,optional_modes=()):
    from football_loop import state
    from passing_target_comparison import decide
    g=load_match(path); rows=g["decisions"]
    t=sample_event(rows,g["seed"])
    dest=output/group/path.name.replace("match-","seed-")
    if t is None:
        save(dest,dict(records=[]))
        return
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def lookup(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def ask(pair):
        return lookup(pair[0]["content"],pair[1]["content"])
    with simulator_slot():
        env,buttons,ids=setup(g,path)
        try:
            obs=env.reset()[0]
            for row in rows[:t]:
                obs=env.step(ids[row["action"]])[0][0]
            initial=state(obs,12,g["features"])
            assert initial==rows[t]["state"]
            snapshot=env.get_state()
            arms={}
            for mode in modes:
                imposed=group=="interventions" and mode!="usual"
                fs=g["features"] if imposed else json.loads((policy(mode)/"features.json").read_text())
                env.set_state(snapshot)
                s=initial;hist=rows[:t].copy();seq=[];checks={};end=None;distance=None
                carrying=True;carried=0.;next_owner=None;travel=[]
                regain=None;ended=False;goals_15=None
                control=[0,0];live=True
                first_receiver=None;advance=0.;counter_live=True
                keeper_depth=metres(initial["ours"][0])[0]+54.4
                peak=keeper_depth;upfield=0.;steps=0;stop_tracking=False
                move=None;hold=0
                if imposed:
                    move,hold=intervention(rows,t,mode) if intervention else (choice(rows,t,rows[t]["reply"],mode)[1]["move"],6)
                controlling=imposed
                for tick in range(HORIZON):
                    i=t+tick
                    if mode=="usual":
                        assert s==rows[i]["state"]
                        key=rows[i]["reply"]
                    else:
                        hist.append(dict(frame=i,state=s))
                        controlling=(controlling and tick<hold and s["score"]==initial["score"] and s["mode"]=="normal"
                                     and s["active"]==initial["active"] and s["possession"]==initial["possession"])
                        key=move if controlling else decide(dict(g,features=fs,decisions=hist),i,ask)
                        if tick==0 and not imposed and (mode in delayed_modes or
                                mode in optional_modes and not hist[-1].get("target_comparison")):
                            assert key==rows[t]["reply"] and not hist[-1].get("target_comparison")
                        elif tick==0 and not imposed:
                            assert hist[-1]["target_comparison"][phase_tag]=="start"
                        hist[-1].update(reply=key,action=buttons[key])
                    seq.append(key)
                    if receipt_metrics and tick<6:
                        prior_position=metres(s["ours"][initial["active"]])
                    raw=env.step(ids[buttons[key]])[0][0]
                    s=state(raw,12,fs)
                    if control_metrics and tick<20:
                        live=live and s["score"]==initial["score"] and s["mode"]=="normal"
                        if live and s["possession"][0]>=0:
                            control[s["possession"][0]]+=1
                    if keeper_metrics and tick<20:
                        stop_tracking=stop_tracking or s["score"]!=initial["score"] or s["mode"]!="normal" or s["possession"][0]==0
                        if not stop_tracking:
                            depth=metres(s["ours"][0])[0]+54.4
                            peak=max(peak,depth)
                            upfield+=depth
                            steps+=1
                    if defensive_metrics:
                        ended=ended or s["score"]!=initial["score"] or s["mode"]!="normal"
                        if not ended and regain is None and s["possession"][0]==0:
                            regain=tick+1
                        if tick==149:
                            goals_15=[s["score"][k]-initial["score"][k] for k in (0,1)]
                    if counter_metrics and tick<40:
                        side,owner=s["possession"]
                        counter_live=counter_live and side!=0 and s["score"]==initial["score"] and s["mode"]=="normal"
                        if counter_live and side==1:
                            gain=(initial["ball"][0]-s["ball"][0])*54.4
                            advance=max(advance,gain)
                            if first_receiver is None and owner!=initial["possession"][1]:
                                first_receiver=[owner,round(gain,2)]
                    if receipt_metrics:
                        if next_owner is None:
                            if s["score"]!=initial["score"] or s["mode"]!="normal":
                                next_owner=[tick+1,"stoppage"]
                            elif s["possession"][0]>=0 and s["possession"]!=initial["possession"]:
                                next_owner=[tick+1,*s["possession"]]
                        if tick<6 and carrying:
                            carrying=(s["possession"]==initial["possession"] and s["score"]==initial["score"] and s["mode"]=="normal")
                            if carrying:
                                carried+=dist(prior_position,metres(s["ours"][initial["active"]]))
                        if tick<12:
                            travel.append(dict(tick=tick+1,owner=s["possession"],button=key,
                                               position=metres(s["ours"][initial["active"]])))
                    if tick==5:
                        n=initial["active"]
                        distance=dist(metres(initial["ours"][n]),metres(s["ours"][n]))
                    if end is None:
                        if s["score"]!=initial["score"]:end=(tick+1,"goal")
                        elif s["mode"]!="normal":end=(tick+1,"stoppage")
                        elif s["possession"][0]==1:end=(tick+1,"opponent")
                    if tick+1 in (1,6,20,50,100,HORIZON):
                        checks[str(tick+1)]=state_hash(s)
                arms[mode]=dict(buttons="".join(seq),checks=checks,end=end or [HORIZON,"window"],metres_six_ticks=distance,
                    goals=[s["score"][j]-initial["score"][j] for j in (0,1)])
                if receipt_metrics:
                    arms[mode].update(carried_first_06s=carried,next_owner=next_owner,first_steps=travel)
                if defensive_metrics:
                    arms[mode].update(regain_before_restart=regain,goals_15s=goals_15)
                if control_metrics:
                    arms[mode]["controlled_ticks_2s"]=control
                if counter_metrics:
                    arms[mode].update(peak_opponent_progress_4s=advance,first_receiver_4s=first_receiver)
                if keeper_metrics:
                    arms[mode].update(initial_keeper_depth=keeper_depth,peak_keeper_depth=peak,
                                      mean_keeper_depth=upfield/steps if steps else keeper_depth,
                                      defensive_ticks=steps)
                env.set_state(snapshot)
                for tick,key in enumerate(seq,1):
                    raw=env.step(ids[buttons[key]])[0][0]
                    if str(tick) in checks:
                        assert state_hash(state(raw,12,fs))==checks[str(tick)]
        finally:
            env.close()
            db.close()
    save(dest,dict(records=[dict(seed=g["seed"],tick=t,arms=arms)]))


def execute():
    from dotenv import load_dotenv
    design()
    load_dotenv(ROOT/".env")
    paths=source_paths()
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    intervention=sys.argv[1]=="interventions"
    if intervention:
        frozen_json(OUT/"intervention-design.json",dict(method="At the same sampled openings, test taking the ranked carry or stopping on the spot for up to six ticks. End the intervention immediately when control, score or mode changes. Use the original hosted policy afterward. Compare uninterrupted possession and all goals over 30 seconds with the original pass. This isolates the tactical options independent of Inkling's propensity to choose them."))
    try:
        cases=collect(paths,"interventions" if intervention else "branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    totals={}
    for m in MODES:
        arms=[r["arms"][m] for r in cases]
        totals[m]=dict(changed=sum(r["arms"][m]["buttons"][0]!=r["arms"]["usual"]["buttons"][0] for r in cases),
            played=len(arms),opponent_within_2s=sum(a["end"][0]<=20 and a["end"][1]=="opponent" for a in arms),
            uninterrupted_seconds_capped_5=round(sum(min(a["end"][0],50) for a in arms)/max(1,10*len(arms)),2),
            goals=[sum(a["goals"][j] for a in arms) for j in (0,1)])
    save(OUT/("interventions.json" if intervention else "probe.json"),totals)
    print("Paired receptions",totals,flush=True)
    modes=["usual",*[m for m in MODES[1:] if totals[m]["changed"]>=4]]
    if intervention or len(modes)<2 or sys.argv[1]=="probe":
        return
    for stage in SEEDS:
        best=run(stage,modes,OUT,SEEDS,player)
        counts={}
        for m in modes[1:]:
            c=Counter()
            for seed in SEEDS[stage]:
                g=load_match(OUT/stage/m/f"match-{seed}.json")
                for row in g["decisions"]:
                    tag=row.get("target_comparison",{})
                    if phase:=tag.get("space_before_pass"):
                        c[phase]+=1
                        c[phase+"_changed"]+=tag["original"]!=row["reply"]
            counts[m]=c
        save(OUT/(stage+"-decisions.json"),counts)
        if not best:
            return
        modes=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    p,m=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(p),result=m))
    if m["passed"] and twenty_clean_wins(m["scores"]):
        p,h=qualification(p,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(p),result=h))


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        execute()
