"""Compare the first different second-defender move and both full-match continuations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_danger_receipt_evals import metrics
from hard_evals import check, read, signature, verified_game
from mark_the_pass_while_a_teammate_closes import NAME, foot, offer
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from shot_preparation import metres


HORIZON=80


def outcome(states,contacts,cue):
    s=states[0]
    future=states[1:]
    result=metrics(s,future)
    target,carrier,n=(cue[k] for k in ("receiver","carrier","active"))
    boundary=next((i for i,z in enumerate(future,1) if z["mode"]!="normal" or z["score"]!=s["score"] or
                   z["possession"][0]==0),len(future))
    attacks=[e for e in contacts if e["tick"]<boundary and e["kind"]==0 and e["team"]==1]
    first=next((e for e in attacks if e["action"] in (4,5,6,7,8)),None)
    next_owner=next((z["possession"][1] for z in future[:boundary] if z["mode"]=="normal" and
                     z["score"]==s["score"] and z["possession"][0]==1 and z["possession"][1]!=carrier),None)
    r=dict(**result,full=len(future)==HORIZON,first_kick=first,first_other_opponent=next_owner,
           named_received=next_owner==target,shot=any(e["action"]==8 for e in attacks))
    if len(future)>=4:
        z=future[3]
        if all(q["mode"]=="normal" and q["score"]==s["score"] and q["possession"]==[1,carrier] and
               q["active"]==n for q in future[:4]):
            passer,receiver=metres(z["theirs"][carrier]),metres(z["theirs"][target])
            here=metres(z["ours"][n])
            r["lane_gap_04s"]=dist(here,foot(here,passer,receiver,.27,.82))
    return r


def inspect(job):
    name,path=job
    seed=int(path.stem[6:])
    folder=study(name)
    source=folder/name/f"seed-{seed}.json"
    dest=folder/"first-covering-move"/path.name
    stamps=[signature(path),signature(source)]
    if dest.is_file():
        prior=read(dest)
        check(prior["sources"]==stamps,"Different source for covered pass")
        return prior
    g=verified_game(path.parent,seed)
    r=read(source)["records"][0]
    check(r["source_sha256"]==stamps[0],"Source match mismatch")
    t=r["first_changed_frame"]
    result=dict(seed=seed,sources=stamps,tick=t)
    if t is not None:
        original="".join(row["reply"] for row in g["decisions"])
        challenger=controls(r,original)
        e=next(x for x in r["lane_cover_choices"] if x["tick"]==t)
        start=g["decisions"][t]["state"]
        cue=offer(start,original[t])
        check(cue and e["receiver"]==cue["receiver"] and e["helper"]==cue["helper"] and
              e["alternative"]==e["key"]==challenger[t] and e["start"]==t,"Different initial choice")
        api=observer()
        from football_loop import state
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(g,path)
            log=Path(tmp)/"contacts"
            try:
                raw=env.reset()[0]
                for key in original[:t]:
                    raw=env.step(ids[keys[key]])[0][0]
                check(state(raw,g["view"],g["features"])==start,"Cover fork diverged before the new direction")
                snap=env.get_state()
                for arm,tape in (("usual",original),("cover",challenger)):
                    env.set_state(snap)
                    states=[start]
                    check(api.football_audit_open(bytes(log))==0,"Cannot log the opposing pass")
                    try:
                        for j,key in enumerate(tape[t:t+HORIZON]):
                            api.football_audit_step(j)
                            raw=env.step(ids[keys[key]])[0][0]
                            states.append(state(raw,g["view"],g["features"]))
                    finally:
                        api.football_audit_open(None)
                    if arm=="usual":
                        expected=[z["state"] for z in g["decisions"][t+1:t+len(states)]]
                        if len(expected)<len(states)-1:
                            expected.append(g["final_state"])
                        check(states[1:]==expected,"Different baseline continuation")
                    else:
                        for key in tape[t+len(states)-1:]:
                            raw=env.step(ids[keys[key]])[0][0]
                        check(state_hash(state(raw,g["view"],g["features"]))==r["end"],"Different full-match ending")
                    result[arm]=outcome(states,physical_log(log.read_text().splitlines()),cue)
                result["cue"]=cue
            finally:
                env.close()
    save(dest,result)
    return result


def main():
    groups=fixtures()
    with ProcessPoolExecutor(2) as pool:
        for group,suffix in (("public",""),("archived","-archive")):
            name=NAME+suffix
            folder=study(name)
            if group=="archived" and not read(study(NAME)/"scorecard.json")["passed"]:
                break
            while not (folder/"design.json").is_file():
                sleep(4)
            dest=folder/"first-covering-move"
            dest.mkdir(exist_ok=True)
            frozen_json(dest/"design.json",dict(code=signature(Path(__file__)),player=signature(folder/"design.json"),
                method="Replay the first actual change on each seed before any score differences. Compare the next "
                "eight seconds of both players' actual responsive controls. Verify every usual observation and "
                "the changed arm's full-time state. Observe first opposing deliberate kick, next controlled rival, "
                "shot attempts during the attack, goals and secure regains. Compare distance to the passing lane "
                "at 0.4 seconds only when the same defender and carrier remain throughout in both continuations."))
            pending=list(groups[group])
            games=[]
            while pending:
                ready=[p for p in pending if (folder/name/p.name.replace("match-","seed-")).is_file()]
                if not ready:
                    sleep(4)
                    continue
                games+=list(pool.map(inspect,[(name,p) for p in ready]))
                pending=[p for p in pending if p not in ready]
            changed=[g for g in games if g["tick"] is not None]
            paired=[g for g in changed if all(g[a]["full"] for a in ("usual","cover"))]
            lanes=[g for g in paired if all("lane_gap_04s" in g[a] for a in ("usual","cover"))]
            totals={}
            for arm in ("usual","cover"):
                c=Counter()
                for g in paired:
                    o=g[arm]
                    c.update({k:o[k] for k in ("shot","named_received","scored","conceded")})
                    c["regains"]+=o["regain"] is not None
                totals[arm]=c
            summary=dict(matches=len(games),changed=len(changed),eligible=len(paired),arms=totals,paired_lane_reads=len(lanes),
                median_lane_change_m=median(g["cover"]["lane_gap_04s"]-g["usual"]["lane_gap_04s"] for g in lanes) if lanes else None)
            save(dest/"results.json",summary)
            print(name,summary,flush=True)
            while not (folder/"scorecard.json").exists():
                sleep(4)


if __name__=="__main__":
    main()
