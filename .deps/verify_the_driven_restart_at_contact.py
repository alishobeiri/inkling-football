"""Verify what the taker actually kicked and who was targeted in the three-way full-match test."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from replay_the_ground_restart import WINDOW,outcomes
from trace_the_sprint_players_matches import load,trace_path


def contacts_between(events,t):
    return [dict(k,tick=k["tick"]-t) for k in events if t<=k["tick"]<t+WINDOW]


def inspect(job):
    group,policy,path=job
    seed=int(path.stem[6:])
    folder=study(policy)
    packet=folder/policy/f"seed-{seed}.json"
    dest=folder/"observed-kicks"/path.name
    stamp=signature(packet)
    if dest.exists():
        r=read(dest)
        check(r["packet"]==stamp,"Different free-kick player")
        return r
    record=read(packet)["records"][0]
    events=record["driven_restart_choices"]
    rows=[]
    censored=0
    if events:
        g=verified_game(path.parent,seed)
        check(record["source_sha256"]==signature(path),"Different free-kick match")
        trace=load(trace_path(group,path))
        tape=controls(record,"".join(r["reply"] for r in g["decisions"]))
        first=next((t for t,(a,b) in enumerate(zip(trace["tape"],tape,strict=True)) if a!=b),None)
        api=observer()
        from football_loop import state
        with simulator_slot(),TemporaryDirectory() as temp:
            env,keys,ids=setup(g,path)
            log=Path(temp)/"contacts"
            try:
                raw=env.reset()[0]
                check(api.football_audit_open(bytes(log))==0,"Cannot observe the complete restart match")
                states=[]
                for t,k in enumerate(tape):
                    states.append(state(raw,g["view"],g["features"]))
                    api.football_audit_step(t)
                    raw=env.step(ids[keys[k]])[0][0]
                states.append(state(raw,g["view"],g["features"]))
            finally:
                api.football_audit_open(None)
                env.close()
            check(states[-1]["score"]==record["challenger"] and state_hash(states[-1])==
                  (record.get("end") or state_hash(g["final_state"])),"Different final state in the free-kick match")
            contacts=physical_log(log.read_text().splitlines())
        if first is not None:
            check(any(e["tick"]==first and e["key"]==tape[first] and e["original"]==trace["tape"][first] for e in events)
                  and states[:first+1]==trace["states"][:first+1],"Different shared restart history")
        for e in events:
            t=e["tick"]
            check(tape[t]==e["key"] and e["original"]=="h" and states[t]["mode"]=="free_kick","Unverified restart choice")
            if t+WINDOW>len(tape):
                censored+=1
                continue
            a=outcomes(states[t],states[t+1:t+WINDOW+1],contacts_between(contacts,t))
            paired=None
            if t==first:
                paired=outcomes(states[t],trace["states"][t+1:t+WINDOW+1],contacts_between(trace["touches"],t))
            rows.append(dict(**e,actual=a,paired_usual=paired))
    result=dict(seed=seed,packet=stamp,censored=censored,events=rows)
    save(dest,result)
    return result


def summarize(games):
    arms={}
    paired={"usual":Counter(),"changed":Counter()}
    for g in games:
        for e in g["events"]:
            a=e["actual"]
            c=arms.setdefault(e["key"],Counter())
            c.update(requests=1,matching_physical_kick=int(a["kick"]=={"h":6,"l":5,"p":4}[e["key"]]),
                     intended_forward=int(a["target"]==e["forward"]),intended_support=int(a["target"]==e["outlet"]))
            c.update({k:a[k] for k in ("scored","conceded","secured","lost_before_secured")})
            if e["paired_usual"]:
                for name,v in (("usual",e["paired_usual"]),("changed",a)):
                    paired[name].update(positions=1,**{k:v[k] for k in ("scored","conceded","secured","lost_before_secured")})
    return dict(matches=len(games),censored=sum(g["censored"] for g in games),by_request=arms,first_changed=paired)


def main():
    for group,suffix in (("public",""),("archived","-archive")):
        policy="driven-free-kicks"+suffix
        folder=study(policy)
        if group=="archived":
            public=study("driven-free-kicks")
            while not (public/"against-sprint-player.json").is_file():
                sleep(5)
            if not (read(public/"scorecard.json")["passed"] and read(public/"against-sprint-player.json")["passed"]):
                break
        while not (folder/"design.json").is_file():
            sleep(5)
        dest=folder/"observed-kicks"
        dest.mkdir(exist_ok=True)
        frozen_json(dest/"design.json",dict(code=signature(Path(__file__)),player=signature(folder/"design.json"),
            method="Reconstruct every complete match with a three-way restart choice and verify its final "
            "state. Attribute each request to the observed kick action and selected receiver, then measure "
            "the next twelve seconds of actual hosted decisions. Pair the first different restart in each "
            "fixture against the original sprint player from a verified identical state. Report later, "
            "potentially overlapping windows by request."))
        pending=list(fixtures()[group])
        games=[]
        with ProcessPoolExecutor(2) as pool:
            while pending:
                ready=[p for p in pending if (folder/policy/p.name.replace("match-","seed-")).is_file()]
                if not ready:
                    sleep(5)
                    continue
                games.extend(pool.map(inspect,[(group,policy,p) for p in ready]))
                pending=[p for p in pending if p not in ready]
        totals=summarize(games)
        save(dest/"results.json",totals)
        print(group,totals,flush=True)


if __name__=="__main__":
    main()
