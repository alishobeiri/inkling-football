"""Test whether holding the intended wing outlet heading through the wind-up changes the receiver."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from check_wing_outlets_at_ball_contact import OUT as CONTACTS
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from manage_a_clean_lead_on_the_wing import OUT as WING
from match_store import save
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT
from shot_preparation import metres
from math import dist


OUT=WING/"hold-the-outlet-heading-through-contact"


def replay(job):
    group,path=job
    seed=int(path.stem[6:])
    p=CONTACTS/"wing"/group/f"seed-{seed}.json"
    packet=WING/group/p.name
    stamp=[signature(p),signature(packet),signature(path)]
    dest=OUT/group/p.name
    if dest.is_file():
        old=read(dest)
        check(old["hashes"]==stamp,"Different wing pass source")
        return old
    plans={e["request"]:e for e in read(p)["cases"] if e["request"] is not None}
    if not plans:
        result=dict(seed=seed,hashes=stamp,cases=[])
        save(dest,result)
        return result
    game=verified_game(path.parent,seed)
    [wing]=read(packet)["records"]
    tape="".join(r["reply"] for r in game["decisions"][:wing["tick"]])+wing["buttons"]
    api=observer()
    from football_loop import state
    cases=[]
    with simulator_slot(),TemporaryDirectory() as temp:
        env,keys,ids=setup(game,path)
        log=Path(temp)/"touches"
        try:
            check(api.football_audit_open(bytes(log))==0,"Native contact log unavailable")
            raw=env.reset()[0]
            reference_ends={}
            for t in range(len(tape)):
                if t in plans and t+40<=len(tape):
                    plan=plans[t]
                    s=state(raw,12,game["features"])
                    heading=plan["key"] if plan["key"] in UNIT else held_key(s)
                    owner=plan["passer"]
                    check(s["active"]==owner and s["possession"]==[0,owner] and tape[t]=="p" and heading in UNIT,
                          "Different physical pass request")
                    snapshot=env.get_state()
                    outcomes=[]
                    for arm in range(3):
                        env.set_state(snapshot)
                        current=raw
                        running=True
                        changed=0
                        future=[]
                        tag=1000*(3*len(cases)+arm+1)
                        for dt in range(40):
                            z=state(current,12,game["features"])
                            key=tape[t+dt]
                            close=dist(metres(z["ball"]),metres(z["ours"][owner]))<1.6
                            running &= (z["mode"]=="normal" and z["score"]==s["score"] and z["active"]==owner
                                        and (z["possession"]==[0,owner] or (z["possession"][0]<0 and close)))
                            if arm and running and 0<dt<=6 and (key in UNIT or key=="x") and key!=heading:
                                key=heading
                                changed+=1
                            api.football_audit_step(tag+dt)
                            current=env.step(ids[keys[key]])[0][0]
                            future.append(state(current,12,game["features"]))
                        if arm==2:
                            check(future==last,"Heading intervention failed repeat")
                        if arm==0:
                            reference_ends[t+40]=state_hash(future[-1])
                        last=future
                        outcomes.append(dict(tag=tag,inputs_changed=changed,
                            controlled=[z["possession"] if z["mode"]=="normal" and z["score"]==s["score"] else [-2,-1] for z in future],
                            gf=future[-1]["score"][0]-s["score"][0],ga=future[-1]["score"][1]-s["score"][1]))
                    env.set_state(snapshot)
                    cases.append(dict(tick=t,heading=heading,passer=owner,intended=plan["intended"],arms=outcomes[:2]))
                api.football_audit_step(-1)
                raw=env.step(ids[keys[tape[t]]])[0][0]
                if t+1 in reference_ends:
                    check(state_hash(state(raw,12,game["features"]))==reference_ends[t+1],"Different baseline continuation")
            check(state_hash(state(raw,12,game["features"]))==wing["end"],"Different complete wing match")
        finally:
            env.close()
            api.football_audit_open(None)
        # Each branch logs with its own positive tag; native match time resets upon restoring a snapshot.
        # Parse one branch at a time so match time and touch identities are local to that branch.
        lines=log.read_text().splitlines()
        for e in cases:
            for arm in e["arms"]:
                tag=arm.pop("tag")
                controls=arm.pop("controlled")
                contacts=physical_log([line for line in lines if line[0] in "PT" and tag<=int(line.split()[1])<tag+40])
                released=None
                for j,touch in enumerate(contacts):
                    if touch["tick"]-tag>=15 or (touch["team"],touch["shirt"])!=(0,e["passer"]):
                        break
                    if touch["kind"]==0 and touch["action"] in (4,5,6,7,8):
                        if touch["action"]==4:
                            released=j
                        break
                arm.update(short=released is not None,target=None,first_touch=None)
                if released is not None:
                    kick=contacts[released]
                    arm["target"]=kick["target"]
                    for after in contacts[released+1:]:
                        stop=after["tick"]-tag
                        if [-2,-1] in controls[max(0,kick["tick"]-tag):stop]:
                            break
                        if (after["team"],after["shirt"])!=(0,e["passer"]):
                            arm["first_touch"]=[after["team"],after["shirt"]]
                            break
    result=dict(seed=seed,hashes=stamp,cases=cases)
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),method="Take every distinct short-pass request "
        "linked to a chosen wing outlet. Preserve the tap and all following non-direction buttons. In one physical "
        "branch only, keep the intended heading instead of a conflicting direction input for at most six ticks "
        "while the original carrier retains the ball or it remains loose at their feet. Then use the same remaining "
        "inputs. Double-replay alternative states, separately observe native kick targets and first contact. "
        "This diagnostic intervention never plays for Inkling. Require more named teammates receiving across the "
        "groups, no fewer teammate touches and no more opponent touches in either before a hosted follow-through test."))
    grades={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            while not (CONTACTS/("wing-"+group+".json")).exists():
                sleep(5)
            (OUT/group).mkdir(exist_ok=True)
            sets=list(pool.map(replay,[(group,p) for p in fixtures()[group]]))
            totals=[Counter(),Counter()]
            for record in sets:
                for e in record["cases"]:
                    for arm,c in zip(e["arms"],totals,strict=True):
                        touch=arm["first_touch"]
                        c.update(cases=1,modified=arm["inputs_changed"]>0,short=arm["short"],
                            native_named=arm["target"]==e["intended"],named=touch==[0,e["intended"]],
                            teammate=bool(touch and touch[0]==0),opponent=bool(touch and touch[0]==1),
                            gf=arm["gf"],ga=arm["ga"])
            grades[group]=totals
            save(OUT/(group+"-results.json"),dict(usual=totals[0],held_heading=totals[1]))
            print(group,totals,flush=True)
    passed=all(b["teammate"]>=a["teammate"] and b["opponent"]<=a["opponent"] and b["ga"]<=a["ga"] and b["gf"]>=a["gf"]
               for a,b in grades.values()) and sum(b["named"]-a["named"] for a,b in grades.values())>0
    save(OUT/"decision.json",dict(test_hosted=passed))


if __name__=="__main__":
    main()
