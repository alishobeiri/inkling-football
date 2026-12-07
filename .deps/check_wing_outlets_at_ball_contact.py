"""Check which shirt the engine targets and who touches the ball after a coached wing pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import re

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from manage_a_clean_lead_on_the_wing import OUT as WING
from match_store import save
from remember_the_outlet_after_a_wing_turn import OUT as FOLLOW
from replay_box_entry_choices import fixtures


OUT=WING/"physical-outlet-recipients-from-eligible-frame"


def selections(record):
    for v in record.get("changes",[]):
        key,tag=v["key"],v["votes"]
        target=tag.get("follow") if key=="p" else None
        if target is None:
            found=re.search(r"(?:^|\s)"+re.escape(key)+r"=(?:face [^|,]+ for a short pass|short ground pass), likely #(\d+)",tag["message"])
            if found:
                target=int(found.group(1))
        if target:
            yield v["tick"],key,target


def inspect(job):
    arm,directory,group,path=job
    seed=int(path.stem[6:])
    packet=directory/group/f"seed-{seed}.json"
    [r]=read(packet)["records"]
    dest=OUT/arm/group/packet.name
    stamp=[signature(path),signature(packet)]
    if dest.exists():
        result=read(dest)
        check(result["hashes"]==stamp,"Wing trace changed")
        return result
    choices=list(selections(r))
    cases=[]
    if choices:
        api=observer()
        from football_loop import state
        game=verified_game(path.parent,seed)
        check(r["source_sha256"]==stamp[0],"Wing source changed")
        baseline="".join(row["reply"] for row in game["decisions"])
        tape=baseline[:r["tick"]]+r["buttons"]
        first=next((t for t,(a,b) in enumerate(zip(baseline,tape,strict=True)) if a!=b),None)
        check(first==r["first_changed_frame"],"Wrong first difference in reconstructed wing tape")
        compact=[]
        with TemporaryDirectory() as tmp,simulator_slot():
            env,keys,ids=setup(game,path)
            log=Path(tmp)/"contacts"
            try:
                raw=env.reset()[0]
                check(api.football_audit_open(bytes(log))==0,"Contact log unavailable")
                for t,key in enumerate(tape):
                    compact.append((int(raw["active"]),int(raw["game_mode"]),tuple(raw["score"]),
                                    int(raw["ball_owned_team"]),int(raw["ball_owned_player"])))
                    api.football_audit_step(t)
                    raw=env.step(ids[keys[key]])[0][0]
                final=state(raw,12,game["features"])
                check(len(tape)==3001 and state_hash(final)==r["end"],"Different full wing trajectory")
            finally:
                api.football_audit_open(None)
                env.close()
            contacts=physical_log(log.read_text().splitlines())
        for t,key,target in choices:
            owner,mode,score,team,shirt=compact[t]
            check(team==mode==0 and owner==shirt,"Wing offer outside possession")
            # A tap may be repeated or queued. Physical release stops the search; a repeat tap does not.
            request=None
            for i in range(t,min(t+11,len(tape))):
                n,m,sc,side,who=compact[i]
                if (n,m,sc,side,who)!=(owner,0,score,0,owner):
                    break
                if tape[i] in ("p","l","h","s"):
                    if tape[i]=="p":
                        request=i
                    break
            case=dict(tick=t,key=key,intended=target,passer=owner,request=request)
            if request is not None:
                first=None
                for j,e in enumerate(contacts):
                    if not request<=e["tick"]<min(request+16,len(tape)):
                        continue
                    if compact[e["tick"]][1:3]!=(0,score) or (e["team"],e["shirt"])!=(0,owner):
                        break
                    if e["kind"]==0 and e["action"] in (4,5,6,7,8):
                        if e["action"]==4:
                            first=(j,e)
                        break
                if first:
                    j,event=first
                    recipient=None
                    for e in contacts[j+1:]:
                        if e["tick"]>=min(event["tick"]+40,len(tape)) or compact[e["tick"]][1:3]!=(0,score):
                            break
                        if (e["team"],e["shirt"])!=(0,owner):
                            recipient=[e["team"],e["shirt"]]
                            break
                    case.update(contact=event["ms"],release_tick=event["tick"],native_target=event["target"],first_touch=recipient)
            cases.append(case)
    result=dict(seed=seed,hashes=stamp,cases=cases)
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),method="Observe actual Hard-match native touches. "
        "For each chosen supporting player, verify a short-pass request by the same ball carrier within ten ticks, "
        "then the first physical kick before another player touches or play stops, within 1.5 seconds. Compare "
        "the named shirt with the engine's target at release and the first different player to touch within "
        "four seconds. Retain conflicting requests without crediting them as kicks. Aggregate shared contacts "
        "only once, attributing them to the last accepted outlet plan. Confirm each complete final state."))
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            for arm,directory in (("wing",WING),("follow",FOLLOW)):
                while not (directory/(group+"-scorecard.json")).exists():
                    sleep(5)
                (OUT/arm/group).mkdir(parents=True,exist_ok=True)
                rows=list(pool.map(inspect,[(arm,directory,group,p) for p in fixtures()[group]]))
                c=Counter()
                for g in rows:
                    c.update(offers=len(g["cases"]),requests=sum(e["request"] is not None for e in g["cases"]))
                    unique={e["contact"]:e for e in g["cases"] if "contact" in e}
                    for e in unique.values():
                        touched=e["first_touch"]
                        c.update(kicks=1,native_named=e["native_target"]==e["intended"],receiver_named=touched==[0,e["intended"]],
                                 teammate_first=bool(touched and touched[0]==0),opponent_first=bool(touched and touched[0]==1),
                                 unresolved=touched is None)
                save(OUT/(arm+"-"+group+".json"),c)
                print(arm,group,c,flush=True)


if __name__=="__main__":
    main()
