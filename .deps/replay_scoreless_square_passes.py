"""Let Inkling choose a square pass, recheck the receiver, and react for the next nine seconds."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache, simulator_slot
from find_scoreless_square_passes import CONFIRM, GROUPS, HORIZON, OUT, PRIOR, clearance
from finish_ground_outlet_matches import setup, state_hash
from lead_contact_policy import decide
from lead_reception import NAMES
from match_store import load_match, save
from onside_passing import margin
from passing_targets import held_key
from phase_controls import options, keys_for
from sampling_protocol import MENU_SUFFIX, defense_sampler, policy_id
from short_pass_projection import projected, ranked_receivers

SYSTEM = ("You attack the goal to the right. At 0-0, compare your present action with a ground pass across goal "
          "to an onside teammate with a better shooting angle. Account for the time to turn and for the nearest "
          "defender. A direction moves and aims; p requests the ground pass. Choose one displayed button."+MENU_SUFFIX)


def release(state, shirt, f):
    if (state["mode"] != "normal" or state["possession"] != [0,shirt] or state["active"] != shirt or
            held_key(state) != f["heading"] or margin(state,f["target"]) > -.3):
        return False
    origin=projected(state,"ours",shirt,0)
    end=projected(state,"ours",f["target"],3)
    rivals=[projected(state,"theirs",j,t) for j,on in enumerate(state["theirs_active"]) if on for t in (0,3)]
    return ranked_receivers(state,f["heading"],2,8)[0][1]==f["target"] and clearance(origin,end,rivals)>=1.2


def decide_menu(ask, f, key, option, controls, stage, shot_distance=None):
    if key == option:
        return key
    if stage=="start":
        context=(f"@ is {shot_distance:.0f} m from goal. Onside teammate #{f['target']} is {f['distance']:.0f} m away "
                 f"across the box, with {f['receiver_space']:.1f} m to the nearest opponent. "
                 f"The ground lane clears the nearest defender by {f['lane']:.1f} m. "
                 f"The teammate's view of goal is about {57.3*f['angle_gain']:.0f} degrees wider.")
    elif stage=="release":
        context=f"@ turned toward onside teammate #{f['target']}. The ground lane is still clear."
    else:
        context=f"@ requested a square pass to #{f['target']}. You still have the ball and the path still looks clear."
    if option=="p":
        label="play the ground pass now"
    else:
        label=("keep aiming" if stage=="hold" else "turn")+" "+NAMES[option]+f" toward #{f['target']}"
    text=f"{context} {key}={controls[key].replace('_',' ')} | {option}={label}"
    reply=ask(SYSTEM,text)
    assert reply in (key,option)
    return reply


def engine(path,group,capture_tick=None):
    from football_loop import state
    from math import dist
    from shot_preparation import metres
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    if "lead_contact" not in fs:
        reference=json.loads((PRIOR/"players/coached/features.json").read_text())
        assert fs=={k:v for k,v in reference.items() if k!="lead_contact"}
        g["features"]=fs=reference
    folder=OUT
    if group.startswith("additional-"):
        folder=OUT/"independent"
    elif group.startswith("prospective-"):
        folder=OUT/group
    cases=[r for r in json.loads((folder/"opportunities.json").read_text())[group]["records"] if r["seed"]==g["seed"]]
    capture={}
    if capture_tick is not None:
        cases=[r for r in cases if r["tick"]==capture_tick]
        assert len(cases)==1
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    raw_cache=sqlite3.connect(CACHE.resolve().as_uri()+"?mode=ro",uri=True)
    @lru_cache(maxsize=10000)
    def ask(system,message):
        model=defense_sampler(fs,system,cp)
        hit=raw_cache.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                              (policy_id(model,system),message)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        if capture_tick is not None:
            raise RuntimeError("The original hosted reply is missing from the replay cache")
        print(json.dumps([system,message]),flush=True)
        return json.loads(input())
    def sample(messages):return ask(messages[0]["content"],messages[-1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for case in cases:
                    tick=case["tick"]
                    while cursor<tick:
                        raw=env.step(ids[rows[cursor]["action"]])[0][0];cursor+=1
                    start=state(raw,g["view"],fs)
                    assert start==rows[tick]["state"]
                    snap=env.get_state();shirt=start["active"]
                    result={}
                    for mode in ("recorded","ground_pass","hosted"):
                        env.set_state(snap);obs=raw;hist=list(rows[:tick]);changed=False;aimed=False;requested=None
                        teammate=None;possession_ended=False;tracking=False;actual_shot_request=False;enemy=False
                        buttons=[];checks={}
                        for j in range(HORIZON):
                            s=state(obs,g["view"],fs);row=dict(frame=tick+j,state=s);hist.append(row)
                            if changed:
                                key=decide(dict(g,decisions=hist),tick+j,sample)
                            else:
                                assert s==rows[tick+j]["state"]
                                row.update(rows[tick+j]);key=row["reply"]
                            usual=key
                            if mode!="recorded":
                                opt=stage=None
                                if j==0:
                                    opt="p" if case["aligned"] else case["heading"];stage="start"
                                elif j==1 and aimed and release(s,shirt,case):
                                    opt="p";stage="release"
                                elif requested is not None and j<=requested+6 and tracking and release(s,shirt,case):
                                    opt=case["heading"];stage="hold"
                                elif j>1:tracking=False
                                if opt:
                                    key=opt if mode=="ground_pass" else decide_menu(ask,case,key,opt,keys,stage,
                                                                                   dist(metres(s["ours"][shirt]),(54.4,0)))
                                    if stage=="start":aimed=key==case["heading"]
                                    if stage in ("start","release") and key=="p":requested=j;tracking=True
                                    if stage=="hold" and key!=opt:tracking=False
                            if key!=usual:changed=True
                            if capture_tick is not None:
                                buttons.append(key);checks[str(j)]=state_hash(s)
                            row.update(reply=key,action=keys[key]);obs=env.step(ids[keys[key]])[0][0]
                            z=state(obs,g["view"],fs)
                            if not changed:assert z==rows[tick+j+1]["state"]
                            if z["score"]!=start["score"]:break
                            if not possession_ended:
                                if z["mode"]!="normal" or z["possession"][0]==1:
                                    possession_ended=True;enemy=z["possession"][0]==1
                                elif z["possession"][0]==0 and z["possession"][1]!=shirt and teammate is None:
                                    teammate=z["possession"][1]
                                if teammate==case["target"] and s["possession"]==[0,teammate] and key=="s":
                                    actual_shot_request=True
                        if capture_tick is not None:capture[mode]=dict(buttons="".join(buttons),checks=checks)
                        result[mode]=dict(gf=z["score"][0],ga=z["score"][1],target_first=teammate==case["target"],
                            teammate_first=teammate is not None,target_requested_shot=actual_shot_request,opponent_recovered=enemy,
                            changed=changed,requested=requested is not None)
                    env.set_state(snap);records.append(dict(seed=g["seed"],tick=tick,arms=result))
            finally:env.close()
    finally:raw_cache.close()
    if capture_tick is not None:
        original=json.loads((folder/group/path.name.replace("match-","seed-")).read_text())["records"]
        assert records==[r for r in original if r["tick"]==capture_tick]
        return dict(seed=g["seed"],tick=capture_tick,arms=capture)
    save(folder/group/path.name.replace("match-","seed-"),dict(records=records))


def main():
    opportunities=json.loads((OUT/"opportunities.json").read_text())
    frozen_json(OUT/"design.json",dict(horizon=HORIZON,system=SYSTEM,method="Restore each recorded square-pass opportunity at 0-0. Compare the actual play, a mechanical pass including turn and rechecked release, and hosted Inkling choosing each turn, release and optional aim reminder. All subsequent buttons react to the branch state with the same frozen model and specialist routing. Compare goals and actual first receivers on separate earlier and later fixtures. Only advance an autonomous prompt that increases goals and named receptions on both groups without conceding more."))
    reports={}
    for group,groups in (("exploration",GROUPS),("holdout",CONFIRM)):
        seeds={r["seed"] for r in opportunities[group]["records"]}
        paths=[PRIOR/g/"coached"/f"match-{s}.json" for g,ss in groups.items() for s in ss if s in seeds]
        cp=(paths[0].parent/"sampler-checkpoint.txt").read_text().strip()
        cache=DecisionCache(CACHE,"",cp)
        cfg=load_match(paths[0])["features"]["passing_target_comparison"]
        for name in ("hard_defense_rl","receipt_outlet"):
            sampler=cfg.get(name,{}).get("sampler")
            if sampler:
                system=cfg[name+"_system"]
                cache.specialists[system]=DecisionCache(cache.path,system,sampler)
        try:
            records=collect(paths,group,cache,OUT,__file__)
        finally:
            for extra in cache.specialists.values():extra.db.close()
            cache.db.close()
        assert len(records)==len(opportunities[group]["records"])
        totals={m:sum((Counter(r["arms"][m]) for r in records),Counter()) for m in ("recorded","ground_pass","hosted")}
        reports[group]=dict(n=len(records),totals=totals)
        print(group,len(records),json.dumps(totals),flush=True)
    passed=all(s["totals"]["hosted"]["gf"]>s["totals"]["recorded"]["gf"] and
               s["totals"]["hosted"]["ga"]<=s["totals"]["recorded"]["ga"] and
               s["totals"]["hosted"]["target_first"]>s["totals"]["recorded"]["target_first"] for s in reports.values())
    save(OUT/"report.json",dict(groups=reports,eligible=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
