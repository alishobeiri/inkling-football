"""Test whether preparing the first touch before a contested regain changes the subsequent loss."""
from collections import Counter,deque
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from audit_own_half_losses import OUT as PROJECT
from branch_runner_or_carrier import CACHE,LATEST,PARENT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from own_half_recovery import approach
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

OUT=PROJECT/"prepare-first-touch"
MODES=("usual","before","on_touch","close_control")
SPAN=150


def starts(game,stage):
    rows=game["decisions"]
    found={}
    if stage=="scoring-losses":
        for e in json.loads((PROJECT/"fresh20.json").read_text())["goals"]:
            if e["seed"]!=game["seed"] or e["origin"]!="regain":
                continue
            for t in range(e["start"]-1,max(0,e["start"]-9),-1):
                if (f:=approach(rows,t)) and f["shirt"]==e["shirt"]:
                    found[t]=dict(f,goal_loss=e["tick"])
                    break
        return found
    last=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-last>=SPAN and (f:=approach(rows,i)):
            found[i],last=f,i
    return found


def possession_outcomes(states,first):
    # Count a missed recovery as a failure to secure the ball. This prevents an action
    # from looking safe just because it avoids our touch entirely.
    regain=next((h for h,z in enumerate(states[1:13],1) if z["mode"]=="normal"
                 and z["score"]==first["score"] and z["possession"][0]==0 and
                 all(v["mode"]=="normal" and v["score"]==first["score"] for v in states[1:h+1])),None)
    retained=loss=exited=False
    if regain is not None:
        end=next((h for h in range(regain+1,len(states)) if states[h]["mode"]!="normal" or
            states[h]["score"]!=first["score"] or states[h]["possession"][0]==1),len(states))
        lost=end<len(states) and states[end]["mode"]=="normal" and states[end]["score"]==first["score"] and states[end]["possession"][0]==1
        loss=lost and end<=regain+30
        retained=end>regain+30 and any(z["possession"][0]==0 for z in states[regain+30:end])
        exited=any(z["possession"][0]==0 and z["ball"][0]>=0 for z in states[regain:end])
    return dict(regain=regain is not None,kept_three=retained,lost_three=loss,controlled_exit=exited,
                gf=states[-1]["score"][0]-first["score"][0],ga=states[-1]["score"][1]-first["score"][1])


def engine(path,stage,study="recovery"):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    if study=="pass_windup":
        from replay_windup_aim import OUT as destination, MODES as modes, pass_outcome as buffer_outcome, opportunities, opening_button
        points=opportunities(g)
    elif study=="buffer":
        from replay_first_time_outlet import OUT as destination, MODES as modes, buffer_outcome, buffer_points, opening_button
        points=buffer_points(g)
    elif study=="receiver":
        from replay_receiver_buttons import OUT as destination, MODES as modes, receiver_outcome as buffer_outcome, receiver_points, opening_button
        points=receiver_points(g)
        fs=dict(fs,mark_or_press={})
    elif study=="reference":
        from replay_reference_regain import OUT as destination, MODES as modes, reference_outcome as buffer_outcome, reference_points, opening_button
        points=reference_points(g,stage)
    elif study=="sequence":
        from replay_reference_sequence import OUT as destination, MODES as modes, predictor, next_reference
        from replay_reference_regain import reference_outcome as buffer_outcome,reference_points
        from player_context import ACTION_KEYS
        points=reference_points(g,stage)
    elif study=="approach_sequence":
        from replay_approach_sequence import OUT as destination, MODES as modes, candidates, next_button
        from replay_reference_sequence import predictor
        from player_context import ACTION_KEYS
        points=candidates(g)
    elif study in ("hosted_sequence","phase_sequence"):
        from recovery_danger import situations
        from recovery_sequence import start_of_recovery
        from replay_ranked_recoveries import OUT as destination, MODES as modes, consequence
        from replay_reference_regain import reference_points
        from test_recovery_read import features
        if study=="phase_sequence":
            from replay_recovery_phases import OUT as destination, MODES as modes, points as phase_points, scoring_loss as consequence
            points=phase_points(g)
        else:
            points=reference_points(g,stage)
        ranked_features=features("ranked")
        assert all(ranked_features[k]==v for k,v in fs.items())
        for t,f in points.items():
            f["situations"]=situations(rows[t]["state"])
    else:
        destination,modes,points=OUT,MODES,starts(g,stage)
    result=[]
    if points:
        names,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
        @lru_cache(maxsize=4096)
        def choose(a,b):
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([a,b]),flush=True)
            return json.loads(input())
        with simulator_slot(),ExitStack() as stack:
            reference_window=study in ("sequence","approach_sequence")
            if reference_window:
                predict=stack.enter_context(predictor())
                recent=deque(maxlen=8)
                previous=0
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rows):
                    if reference_window:
                        recent.append((raw,previous))
                    if i in points:
                        initial=state(raw,12,fs)
                        assert initial==r["state"]
                        snap=env.get_state()
                        f=points[i]
                        outcomes={}
                        for mode in modes:
                            env.set_state(snap)
                            hist=rows[:i].copy()
                            states=[initial]
                            received=None
                            complete=False
                            released=False
                            altered=0
                            if reference_window:
                                raw_window=recent.copy()
                                reserved=None
                                reference_steps=0
                            for h in range(SPAN):
                                s=states[-1]
                                hist.append(dict(frame=i+h,state=s))
                                own=s["possession"]==[0,f["shirt"]]
                                if h<=12 and received is None and own and s["active"]==f["shirt"]:
                                    received=h
                                same=s["active"]==f["shirt"] and s["mode"]=="normal" and s["score"]==initial["score"]
                                key=None
                                if mode=="usual":
                                    key=rows[i+h]["reply"]
                                elif study in ("hosted_sequence","phase_sequence"):
                                    released=released or s["possession"]!=[0,f["shirt"]] or s["active"]!=f["shirt"]
                                    if not complete and start_of_recovery(hist,i+h)==i:
                                        if mode=="ranked" or (mode=="after_release")==released:
                                            a,b=messages_at(dict(g,decisions=hist,features=ranked_features),i+h)
                                            key=choose(a["content"],b["content"])
                                            if study=="phase_sequence":
                                                old=messages_at(dict(g,decisions=hist),i+h)
                                                altered+=key!=choose(old[0]["content"],old[1]["content"])
                                    else:
                                        complete=True
                                elif study=="approach_sequence":
                                    if not complete:
                                        key,reserved,complete=next_button(mode,states,f,raw_window,reserved,predict)
                                        reference_steps+=int(key is not None)
                                elif study=="sequence":
                                    if not complete:
                                        key,reserved=next_reference(mode,states,f,raw_window,reserved,predict)
                                        complete=key is None
                                        reference_steps+=int(key is not None)
                                elif study!="recovery":
                                    key=opening_button(mode,h,states,f)
                                elif mode=="close_control":
                                    if h==0:
                                        key="d"
                                    elif not complete and "dribble" in s["sticky"] and (
                                            not same or h>=12 or received is not None and (not own or h-received>=3)):
                                        key="D"
                                        complete=True
                                elif not complete:
                                    if not same or received is not None and not own:
                                        complete=True
                                    elif mode=="before" and h<2 or received is not None and h-received<3:
                                        key=f["exit"]
                                if key is None:
                                    a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                    key=choose(a["content"],b["content"])
                                hist[-1].update(reply=key,action=keys[key])
                                obs,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                z=state(obs[0],12,fs)
                                if reference_window:
                                    raw_window.append((obs[0],ACTION_KEYS.index(key) if key in ACTION_KEYS else None))
                                if mode=="usual":
                                    assert z==rows[i+h+1]["state"]
                                if mode=="close_control" and h==0 and z["mode"]=="normal" and z["score"]==initial["score"]:
                                    assert "dribble" in z["sticky"]
                                states.append(z)
                            outcomes[mode]=possession_outcomes(states,initial)
                            if study in ("hosted_sequence","phase_sequence"):
                                outcomes[mode].update(consequence(states))
                                if study=="phase_sequence":
                                    outcomes[mode]["altered"]=altered
                            elif study not in ("recovery","approach_sequence"):
                                outcomes[mode].update(buffer_outcome(states,f))
                            if reference_window:
                                outcomes[mode]["reference_steps"]=reference_steps
                        result.append(dict(seed=seed,tick=i,facts=f,outcomes=outcomes))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
                    if reference_window:
                        previous=ACTION_KEYS.index(r["reply"]) if r["reply"] in ACTION_KEYS else None
                assert state(raw,12,fs)==g["final_state"]
            finally:
                env.close()
                db.close()
    save(destination/stage/path.name.replace("match-","seed-"),dict(records=result))


if __name__=="__main__" and sys.argv[1:2]==["--engine"]:
    engine(Path(sys.argv[2]),sys.argv[3])
elif __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=groups()
    cohorts={"scoring-losses":sorted(LATEST.glob("match-*.json")),"development":sets["train"][:32],"confirmation":sets["test"]}
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in v] for k,v in cohorts.items()},method=(
        "From observable positions just before a possible regain in our half, compare regular play; shaping "
        "the first touch away from the challenger starting up to two ticks early; the same direction only "
        "upon getting possession; or arming close control before contact and releasing it shortly after. "
        "Measure actual team recoveries within 1.2 seconds, uninterrupted possession three seconds later, "
        "controlled exits across halfway before losing it, and both goals in 15 seconds. Count misses in "
        "the denominator. Compare selected scoring losses separately. Confirm techniques that keep more "
        "recoveries or increase controlled exits without worsening the other, regains, either goal total "
        "or quick losses.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        modes=list(MODES[1:])
        for stage,files in cohorts.items():
            rs=collect(files,stage,cache,OUT,__file__)
            totals={m:Counter() for m in MODES}
            for r in rs:
                for m,v in r["outcomes"].items():
                    totals[m].update(cases=1,**v)
            if stage!="scoring-losses":
                b=totals["usual"]
                modes=[m for m in modes if (a:=totals[m])["regain"]>=b["regain"] and a["gf"]>=b["gf"] and a["ga"]<=b["ga"]
                       and a["lost_three"]<=b["lost_three"] and a["kept_three"]>=b["kept_three"]
                       and a["controlled_exit"]>=b["controlled_exit"] and
                       (a["kept_three"]>b["kept_three"] or a["controlled_exit"]>b["controlled_exit"])]
            save(OUT/(stage+".json"),dict(totals=totals,eligible=modes,events=rs if stage=="scoring-losses" else []))
            print(stage,totals,modes,flush=True)
            if not modes:
                break
        save(OUT/"decision.json",dict(eligible=modes,stage=stage))
    finally:
        cache.db.close()
