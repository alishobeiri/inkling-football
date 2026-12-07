"""Check whether keeping the chosen outfield heading through foot contact delivers a different pass."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import HORIZON,physical_log,resolve
from hard_evals import check,read,signature,verified_game
from match_store import save
from pass_release_direction import near_passer
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT
from test_the_lower_risk_windup_direction import OUT as SINGLE,outcome,totals


OUT=SINGLE/"steer-through-contact"


def replay(job):
    group,path=job
    packet=SINGLE/group/path.name
    source=read(packet)
    openings={e["tick"]:e for e in source["events"] if e["offer"]}
    results={}
    if not openings:
        return results
    api=observer()
    from football_loop import state
    g=verified_game(path.parent,source["seed"])
    check(source["hashes"][0]==signature(path),"Different pass match")
    rows=g["decisions"]
    with simulator_slot(),TemporaryDirectory() as folder:
        env,keys,ids=setup(g,path)
        log=Path(folder)/"touches"
        try:
            raw=env.reset()[0]
            for t in range(max(openings)+1):
                if t in openings:
                    e=openings[t]
                    initial=rows[t]["state"]
                    passer=initial["active"]
                    check(state(raw,g["view"],g["features"])==initial,"Different pass opening")
                    snap=env.get_state()
                    arms={}
                    for label in ("normal","hold_planned","hold_outfield"):
                        chosen=e["offer"]["original" if label=="hold_planned" else "alternate"]["heading"]
                        for repeat in range(1 if label=="normal" else 2):
                            env.set_state(snap)
                            states=[initial]
                            touches=[]
                            changed=[]
                            pending=True
                            for j in range(HORIZON):
                                usual=rows[t+j]["reply"]
                                key=usual
                                s=states[-1]
                                pending=pending and j<16 and near_passer(s,passer) and s["score"]==initial["score"]
                                if label!="normal" and j>=2 and pending and usual in (*UNIT,"5"):
                                    key=chosen
                                    if key!=usual:
                                        changed.append(j)
                                check(api.football_audit_open(bytes(log))==0,"Cannot log foot contact")
                                try:
                                    api.football_audit_step(j)
                                    next_state=state(env.step(ids[keys[key]])[0][0],g["view"],g["features"])
                                finally:
                                    api.football_audit_open(None)
                                now=physical_log(log.read_text().splitlines())
                                pending=pending and not any((v["team"],v["shirt"])!=(0,passer) or
                                    (v["kind"]==0 and v["action"] in (4,5,6,7,8)) for v in now)
                                states.append(next_state)
                                touches.extend(now)
                            contact=resolve(dict(tick=0,passer=passer),states,touches,[v["tick"] for v in touches])
                            result=outcome(contact,states)
                            if label=="normal":
                                check(result==e["normal"],"Ordinary direction result changed")
                            if repeat:
                                check(result==arms[label] and saved_states==states,"Repeated contact or trajectory changed")
                            else:
                                arms[label]=result
                                saved_states=states
                        arms[label]["changed_ticks"]=changed
                    results[(g["seed"],t)]=arms
                    env.set_state(snap)
                raw=env.step(ids[rows[t]["action"]])[0][0]
        finally:
            env.close()
    return results


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(SINGLE/"design.json"),
        method="For every prior steering offer, keep either the planned heading or the lower-risk outfield heading "
               "on subsequent steering inputs while the original kick is pending. Stop intervening at actual foot "
               "contact or loss of reach. Preserve other button presses and verify each alternate twice. Compare "
               "with the single-input intervention and the ordinary match. Report target changes and next touches "
               "before considering another live prompt. These fixed input sequences are mechanical controls."))
    groups=fixtures()
    summary={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            while not (SINGLE/(group+"-result.json")).is_file():
                sleep(10)
            packets=[read(SINGLE/group/p.name) for p in groups[group]]
            jobs=[(group,p) for p,r in zip(groups[group],packets,strict=True) if any(e["offer"] for e in r["events"])]
            forks={k:v for rs in pool.map(replay,jobs) for k,v in rs.items()}
            events=[dict(e,seed=p["seed"]) for p in packets for e in p["events"]]
            offers=[e for e in events if e["offer"]]
            for e in offers:
                e.update(forks[e["seed"],e["tick"]])
            summary[group]={}
            for arm in ("normal","alternate","hold_planned","hold_outfield"):
                picks=[arm if e["offer"] else "normal" for e in events]
                stats=totals(events,picks)
                stats["changed"]=len(offers) if arm=="alternate" else sum(
                    bool(e[arm].get("changed_ticks")) for e in offers)
                stats["different_target"]=sum(e[arm]["target"]!=e["normal"]["target"] for e in offers
                                               if e[arm]["target"] is not None and e["normal"]["target"] is not None)
                stats["outfield_target_delivered"]=sum(e[arm]["target"]==e["offer"]["alternate"]["shirt"] for e in offers)
                summary[group][arm]=stats
            save(OUT/(group+"-offers.json"),offers)
            save(OUT/"results.json",summary)
            print(group,summary[group],flush=True)


if __name__=="__main__":
    main()
