"""Observe real passes and whistles after two possible short defensive runs, with matched subsequent inputs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from let_inkling_set_the_defensive_line import outcomes,toward_goal
from match_store import save
from read_our_defensive_offside_line import OUT as STUDY
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction


OUT=STUDY/"physical-line-at-contact"
DURATION=60


def observe_trace(lines,states,info):
    stop=next((i for i,s in enumerate(states) if s["mode"]!="normal" or s["score"]!=states[0]["score"]),len(states))
    touches=[c for c in physical_log(lines) if c["tick"]<stop]
    first=next((c for c in touches if (c["team"],c["shirt"])!=(1,info["carrier"]) or
                c["kind"]==0 and c["action"] in (4,5,6,7,8)),None)
    # Read the engine's actual offside decision separately from estimated geometry at the previous 10Hz observation.
    calls=[tuple(map(int,l.split()[1:])) for l in lines if l.startswith("W ")]
    counts=dict(whistle_against_opponent=any(team==1 and tick<stop for tick,ms,team,shirt,act,kind in calls),
                whistle_for_named_runner=any(team==1 and shirt==info["runner"] and tick<stop
                    for tick,ms,team,shirt,act,kind in calls))
    if not first or first["team"]!=1 or first["shirt"]!=info["carrier"] or first["kind"]!=0 or first["action"] not in (4,5,6):
        return counts
    t=first["tick"];s=states[t]
    line=min(0.,metres(s["ball"])[0],sorted(metres(p)[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
    margin=line-metres(s["theirs"][info["runner"]])[0]
    counts.update(carrier_passed_first=True,pass_aimed_at_runner=first["target"]==info["runner"],
                  runner_beyond_line_at_pass=margin>.25,release_tick=t,
                  runner_margin_at_observation_m=round(margin,3))
    return counts


def inspect(job):
    group,path=job
    packet=STUDY/group/path.name
    stamp=signature(packet)
    dest=OUT/group/path.name
    if dest.exists():
        data=read(dest)
        check(data["opening"]==stamp,"Line snapshot changed")
        return data["events"]
    study=read(packet)
    events=[]
    if study["events"]:
        api=observer()
        from football_loop import state
        g=verified_game(path.parent,study["seed"])
        check(study["source"]==signature(path),"Different source for the defensive line")
        rows=g["decisions"]
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for e in study["events"]:
                    t=e["tick"];info=e["info"];n=info["defender"]
                    for r in rows[cursor:t]:
                        raw=env.step(ids[r["action"]])[0][0]
                    cursor=t
                    initial=rows[t]["state"]
                    check(state(raw,12,g["features"])==initial,"Line opening differs")
                    snapshot=env.get_state()
                    arms={}
                    for arm in ("usual","align","track"):
                        env.set_state(snapshot)
                        log=Path(tmp)/arm
                        check(api.football_audit_open(bytes(log))==0,"Failed to open line contact trace")
                        states=[initial];buttons=[];pending=True
                        for age in range(DURATION):
                            s=states[-1];key=rows[t+age]["reply"]
                            pending &= (age<6 and s["active"]==n and s["possession"]==[1,info["carrier"]]
                                       and s["mode"]=="normal" and s["score"]==initial["score"])
                            if pending and arm!="usual":
                                me=metres(s["ours"][n]);runner=projected(s,"theirs",info["runner"],4)
                                line=min(0.,metres(s["ball"])[0],sorted(metres(p)[0]
                                    for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j!=n and on)[1])
                                if arm=="align":
                                    # Stop forcing movement once level with the back line.
                                    pending=line-me[0]>.35
                                    if pending:
                                        target=min(line,me[0]+4),me[1]+max(-1.4,min(1.4,runner[1]-me[1]))
                                        key=direction(target,me)
                                else:
                                    key=direction(toward_goal(runner,1.6),me)
                            api.football_audit_step(age)
                            raw=env.step(ids[keys[key]])[0][0]
                            states.append(state(raw,12,g["features"]))
                            buttons.append(key)
                        api.football_audit_open(None)
                        if arm=="usual":
                            check(states[1:]==[r["state"] for r in rows[t+1:t+DURATION+1]],"Reference sequence differs")
                        else:
                            env.set_state(snapshot)
                            for key,z in zip(buttons,states[1:],strict=True):
                                check(state(env.step(ids[keys[key]])[0][0],12,g["features"])==z,"Defensive replay diverged")
                        arms[arm]=dict(actual=observe_trace(log.read_text().splitlines(),states,info),
                            outcomes=outcomes(states[1:],initial),first_six="".join(buttons[:6]))
                    events.append(dict(seed=g["seed"],tick=t,arms=arms))
                    env.set_state(snapshot)
                    raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None)
                env.close()
    save(dest,dict(opening=stamp,events=events))
    return events


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(STUDY/"design.json"),
        method="Restore all 266 eligible match states. Keep the original six-second continuation, or allow up to "
        "six ticks of moving level with the back line or tracking the runner goal-side. Stop interventions on "
        "loss of the same defender, carrier, or open play. Replay changed action tapes twice. Record the engine's "
        "actual pass contact and target, offside whistles and geometry at the observation immediately before "
        "release. The later controls are deliberately matched to measure the short run. These are diagnostic "
        "outcomes, not results of an autonomous match."))
    for group in ("public","archived"):
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            es=[e for batch in pool.map(inspect,[(group,p) for p in fixtures()[group]]) for e in batch]
        check(len(es)==read(STUDY/(group+"-report.json"))["openings"],"Incomplete defensive-line experiment")
        totals={}
        for name in ("usual","align","track"):
            c=Counter()
            for e in es:
                a=e["arms"][name]
                c.update({k:v for k,v in a["actual"].items() if isinstance(v,bool)})
                c.update(a["outcomes"])
                c.update(changed=e["arms"]["usual"]["first_six"]!=a["first_six"])
            totals[name]=c
        save(OUT/(group+"-report.json"),dict(cases=len(es),totals=totals))
        print(group,len(es),totals,flush=True)


if __name__=="__main__":
    main()
