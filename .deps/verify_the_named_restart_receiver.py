"""Trace the ball from the aim choice through the first player who actually controls the pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from choose_the_ground_restart import opening
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_free_kick_receivers import delivery
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from test_the_named_receiver_in_full_matches import NAME


def inspect(job):
    policy,p=job
    seed=int(p.stem[6:])
    folder=study(policy)
    source=folder/policy/f"seed-{seed}.json"
    stamp=signature(source)
    dest=folder/"actual-receivers"/p.name
    if dest.is_file():
        result=read(dest)
        check(result["packet"]==stamp,"Different match in the receiver audit")
        return result
    r=read(source)["records"][0]
    requests=[e for e in r["numbered_kick_choices"] if e["key"]=="p"]
    events=[]
    if requests:
        api=observer()
        from football_loop import state
        g=verified_game(p.parent,seed)
        check(signature(p)==r["source_sha256"],"Wrong kickoff in the receiver audit")
        tape=controls(r,"".join(row["reply"] for row in g["decisions"]))
        with simulator_slot(),TemporaryDirectory() as tmp:
            log=Path(tmp)/"kicks"
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0]
                states=[state(raw,g["view"],g["features"])]
                check(api.football_audit_open(bytes(log))==0,"Cannot observe restart recipients")
                for t,k in enumerate(tape):
                    api.football_audit_step(t)
                    raw=env.step(ids[keys[k]])[0][0]
                    states.append(state(raw,g["view"],g["features"]))
            finally:
                api.football_audit_open(None)
                env.close()
            contacts=physical_log(log.read_text().splitlines())
        check(states[-1]["score"]==r["challenger"] and state_hash(states[-1])==
              (r.get("end") or state_hash(g["final_state"])),"Different final score or state")
        state_rows=[dict(state=s) for s in states]
        for e in requests:
            t=e["tick"]
            check(states[t]["mode"]=="free_kick" and tape[t]=="p","Ground restart missing from tape")
            offer=opening(state_rows,t,e["original"])
            check(offer is not None,"Receiver options could not be recovered for this restart")
            end=next((j for j in range(t+1,len(states)) if states[j]["mode"]!="free_kick"),len(states))
            kick=next((k for k in contacts if t<=k["tick"]<end and k["kind"]==0 and k["action"] in DELIBERATE),None)
            choices=[d for d in r["restart_aim_choices"] if d["start"]==t]
            for d in choices:
                check(d["tick"]<end and tape[d["tick"]]==d["key"] and d["outlet"]==offer["outlet"],
                      "Aiming input or named outlet differs from replay")
            # If the taker later abandons the aim, preserve that fact separately.
            aimed=[d for d in choices if d["key"]!=d["original"]]
            window=min(t+120,len(tape))
            actual=delivery(states,contacts,kick,window) if kick and kick["tick"]<window else None
            if actual:
                check(actual["taker"]==states[t]["active"] and actual["team"]==0,"Different free-kick taker")
            events.append(dict(tick=t,forward=offer["forward"],support=offer["outlet"],changed_inputs=len(aimed),
                returned_to_usual=bool(aimed and choices[-1]["original"]==choices[-1]["key"]),
                full_window=t+120<=len(tape),actual=actual))
    result=dict(seed=seed,packet=stamp,events=events)
    save(dest,result)
    return result


def main():
    for group,suffix in (("public",""),("archived","-archive")):
        if group=="archived":
            pub=study(NAME)
            while not (pub/"against-numbered-ground-pass.json").is_file():
                sleep(10)
            if not all(read(pub/f)["passed"] for f in ("scorecard.json","against-sprint-player.json","against-numbered-ground-pass.json")):
                break
        policy=NAME+suffix
        folder=study(policy)
        while not (folder/"design.json").is_file():
            sleep(5)
        output=folder/"actual-receivers"
        output.mkdir(exist_ok=True)
        frozen_json(output/"design.json",dict(code=signature(Path(__file__)),source=signature(folder/"design.json"),
            method="Verify each full native tape containing a ground-pass choice. Compare the engine's intended "
            "shirt and first controlled touch by either team with the nearby shirt named in the aim prompt. "
            "Group by whether the model changed at least one input to aim at that shirt. Record abandoned aims "
            "and incomplete goal windows. Twelve-second outcomes use the live match."))
        pending=list(fixtures()[group])
        counts={}
        with ProcessPoolExecutor(2) as pool:
            while pending:
                ready=[p for p in pending if (folder/policy/p.name.replace("match-","seed-")).is_file()]
                if not ready:
                    sleep(5)
                    continue
                for packet in pool.map(inspect,[(policy,p) for p in ready]):
                    for e in packet["events"]:
                        group_name="aimed at support" if e["changed_inputs"] else "usual aim"
                        a=e["actual"]
                        c=counts.setdefault(group_name,Counter())
                        c.update(requests=1,abandoned=e["returned_to_usual"],full_windows=e["full_window"],
                                 named=e["support"] is not None)
                        if a:
                            c.update(kicks=1,ground=a["action"]==4,secured=a["secured"],lost=a["lost_before_secured"],
                                targeted_support=e["support"] is not None and a["target"]==e["support"],
                                first_control_by_support=a["first_control"]==[0,e["support"]])
                            if e["full_window"]:
                                c.update(scored=a["scored"],conceded=a["conceded"])
                pending=[p for p in pending if p not in ready]
        save(output/"results.json",dict(matches=len(fixtures()[group]),arms=counts))
        print(group,counts,flush=True)


if __name__=="__main__":
    main()
