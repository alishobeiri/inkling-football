"""Follow each matched attack beyond the original eight-second measurement until it resolves."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import CACHE,check,read,signature,verified_game
from let_inkling_set_the_defensive_line import OUT as GEOMETRY,outcomes
from match_store import save
from replay_box_entry_choices import fixtures
from sampling_protocol import defense_sampler,policy_id
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import after_loss,decide,defend,defend_cross


OUT=GEOMETRY/"until-the-attack-ends"
WINDOW=300


def end_of_attack(states,start):
    stable=0
    for age,z in enumerate(states,1):
        if z["score"]!=start["score"]:
            return age,"their goal" if z["score"][1]>start["score"][1] else "our goal"
        if z["mode"]!="normal":
            return age,"stoppage"
        stable=stable+1 if z["possession"][0]==0 else 0
        if stable>=3:
            return age,"regained"
    return None


def assess(initial,states,log,total):
    stop=end_of_attack(states,initial)
    age,reason=stop or (len(states),"full time" if total<WINDOW else "30 s")
    shots=[c for c in physical_log(log) if c["tick"]<age and c["team"]==1 and c["kind"]==0 and c["action"]==8]
    return dict(reason=reason,ticks=age,shot=bool(shots),shots=len(shots),goal=reason=="their goal",
                goal_after_8s=reason=="their goal" and age>80,regained=reason=="regained",
                unresolved_at_8s=age>80 or reason=="full time" and age==80)


def run(path,group):
    old=GEOMETRY/group/path.name.replace("match-","seed-")
    cases=read(old)["records"]
    dest=OUT/group/old.name
    if not cases:
        save(dest,dict(records=[]))
        return
    api=observer()
    from football_loop import state
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"];fs=g["features"]
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    records=[]
    with sqlite3.connect(f"file:{CACHE}?mode=ro",uri=True) as db,simulator_slot(),TemporaryDirectory() as tmp:
        @lru_cache(maxsize=8192)
        def ask(system,text):
            pid=policy_id(defense_sampler(fs,system,checkpoint),system)
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pid,text)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([system,text]),flush=True)
            return json.loads(input())
        def choose(prompt):
            return ask(prompt[0]["content"],prompt[1]["content"])
        def ordinary(live,t):
            k=decide(live,t,choose)
            k=after_loss(live,t,defend_cross(live,t,k,choose),choose)
            return defend(live,t,k,choose) if "unranked_defender_options" in fs else k
        env,keys,ids=setup(g,path)
        try:
            cursor=0
            raw=env.reset()[0]
            for e in cases:
                t=e["tick"];initial=rows[t]["state"]
                for row in rows[cursor:t]:
                    raw=env.step(ids[row["action"]])[0][0]
                check(state(raw,12,fs)==initial,"Different start of attack")
                cursor=t
                snapshot=env.get_state()
                total=min(WINDOW,len(rows)-t)
                arms={}
                for key in dict.fromkeys(e["choices"][k] for k in ("usual","basic","valued")):
                    old_arm=e["arms"][key]
                    tape=old_arm["buttons"]
                    env.set_state(snapshot)
                    log=Path(tmp)/"touches"
                    check(api.football_audit_open(bytes(log))==0,"Cannot observe attacking shots")
                    states=[];buttons=list(tape)
                    for age,k in enumerate(tape):
                        api.football_audit_step(age)
                        raw=env.step(ids[keys[k]])[0][0]
                        states.append(state(raw,12,fs))
                    api.football_audit_open(None)
                    check(state_hash(states[-1])==old_arm["end"] and outcomes(states,initial)==old_arm["outcomes"],
                          "Eight-second comparison no longer reproduces")
                    if end_of_attack(states,initial) is None and total>len(tape):
                        # Rebuild the normal model history, including its prompt tags, on the changed trajectory.
                        env.set_state(snapshot)
                        raw=env.unwrapped.observation()[0]
                        check(api.football_audit_open(bytes(log))==0,"Cannot observe extended attack")
                        history=rows[:t]
                        live=dict(g,decisions=history)
                        own_run=0
                        for age in range(total):
                            i=t+age
                            s=state(raw,12,fs)
                            if key==e["choices"]["usual"]:
                                check(s==rows[i]["state"],"Extended baseline state differs")
                                picked=rows[i]["reply"]
                            else:
                                row=dict(frame=i,state=s);history.append(row)
                                picked=ordinary(live,i)
                                if age==0:
                                    check(picked==rows[t]["reply"],"Different usual first action")
                                    picked=key
                                row.update(reply=picked,action=keys[picked])
                            if age<len(tape):
                                check(picked==tape[age],"Different coached button before eight seconds")
                            api.football_audit_step(age)
                            raw=env.step(ids[keys[picked]])[0][0]
                            z=state(raw,12,fs)
                            own_run=own_run+1 if z["possession"][0]==0 else 0
                            if age<len(tape):
                                check(z==states[age],"Different native state in original window")
                            else:
                                states.append(z);buttons.append(picked)
                                if z["score"]!=initial["score"] or z["mode"]!="normal" or own_run>=3:
                                    break
                        api.football_audit_open(None)
                        env.set_state(snapshot)
                        for k,z in zip(buttons,states,strict=True):
                            check(state(env.step(ids[keys[k]])[0][0],12,fs)==z,"Extended attack replay differs")
                    arms[key]=assess(initial,states,log.read_text().splitlines(),total)
                records.append(dict(seed=g["seed"],tick=t,choices=e["choices"],arms=arms))
                env.set_state(snapshot)
                raw=env.unwrapped.observation()[0]
        finally:
            api.football_audit_open(None)
            env.close()
    save(dest,dict(records=records,source=signature(old)))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(GEOMETRY/"design.json"),
        method="Include every geometry-menu opening. Recover the actual eight-second action tapes for the "
        "usual, basic and offside-line reads. If the attack remains live, continue the same reactive player from "
        "that state until a score, a stoppage, three consecutive ticks of our possession, full time or thirty "
        "seconds from the decision. Verify all new actions and native states, record physical opposition shots, "
        "and separate goals after eight seconds. These are paired attacks, not independent whole matches."))
    for group in ("public","archived"):
        while not (GEOMETRY/(group+"-scorecard.json")).exists():
            sleep(5)
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            records=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(records)==read(GEOMETRY/(group+"-scorecard.json"))["openings"],"Missing matched attack")
        totals={k:Counter() for k in ("usual","basic","valued")}
        for e in records:
            for name,counts in totals.items():
                a=e["arms"][e["choices"][name]]
                counts.update({k:a[k] for k in ("shot","shots","goal","goal_after_8s","regained","unresolved_at_8s")})
                counts.update({"ended with "+a["reason"]:1})
        # Only count a prevented goal as a resolution when this branch actually ended inside the observation window.
        paired=Counter()
        for e in records:
            a,b=[e["arms"][e["choices"][k]] for k in ("usual","valued")]
            if a["goal"] and not b["goal"]:
                paired["baseline goal, line "+b["reason"]]+=1
            if b["goal"] and not a["goal"]:
                paired["line goal, baseline "+a["reason"]]+=1
        report=dict(cases=len(records),totals=totals,paired_outcomes=paired)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        run(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
