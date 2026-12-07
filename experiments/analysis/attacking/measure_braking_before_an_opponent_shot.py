"""Replay a brief reduction in speed and check whether it acts early enough on real scoring attacks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from brake_before_the_shot import COOLDOWN,offer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from passing_targets import held_key
from replay_defense_before_the_scoring_kick import SOURCE, STUDY
from shot_preparation import metres


OUT=STUDY/"braking-on-the-actual-approach"
HORIZON=50


def fixture(path):
    from football_loop import state
    dest=OUT/"replays"/path.name
    stamp=dict(trace=signature(path),script=signature(Path(__file__)),coach=signature(Path(offer.__code__.co_filename)))
    if dest.is_file():
        record=read(dest)
        check(stamp==record["stamp"],"Different braking test")
        return record
    seed=int(path.stem[6:])
    game=verified_game(path.parent,seed)
    rows=game["decisions"]
    full=[r["state"] for r in rows]+[game["final_state"]]
    goals=[t for t in range(1,len(full)) if full[t]["score"][1]>full[t-1]["score"][1]]
    first=goals[0] if goals else None
    last=-COOLDOWN
    openings=[]
    for t,r in enumerate(rows):
        if r["state"]["score"][1] or t+HORIZON>len(rows):
            break
        if t-last>=COOLDOWN and offer(r["state"],r["reply"]) is not None:
            openings.append(t)
            last=t
    records=[]
    if openings:
        fs=game["features"]
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for t in range(openings[-1]+1):
                    if t in openings:
                        s=full[t]
                        check(state(raw,12,fs)==s,"Wrong original position")
                        snap=env.get_state()
                        arms={}
                        for name,first_input,reapply in (("usual",None,False),("hold_heading","5",False),
                                                        ("brake","R",False),("short_brake","R",True)):
                            buttons=[r["reply"] for r in rows[t:t+HORIZON]]
                            if first_input:
                                buttons[0]=first_input
                            if reapply:
                                buttons[6]="r"
                            repeat=[]
                            for _ in range(2 if first_input else 1):
                                env.set_state(snap)
                                repeat.append([state(env.step(ids[keys[k]])[0][0],12,fs) for k in buttons])
                            z=repeat[-1]
                            check(z==(repeat[0] if first_input else full[t+1:t+HORIZON+1]),"Native braking test diverged")
                            if name in ("brake","short_brake"):
                                check("sprint" not in z[0]["sticky"],"Sprint failed to release")
                                if reapply:
                                    check("sprint" in z[6]["sticky"] or z[6]["mode"]!="normal","Sprint failed to resume")
                            speed=sum(dist(metres(a["ours"][s["active"]]),metres(b["ours"][s["active"]]))
                                      for a,b in zip([s,*z[:5]],z[:6]))
                            arms[name]=dict(**metrics(s,z),travel_first_06s=speed)
                        env.set_state(snap)
                        records.append(dict(tick=t,same_heading=held_key(s)==rows[t]["reply"],arms=arms))
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    record=dict(seed=seed,stamp=stamp,first_conceded_tick=first,events=records)
    save(dest,record)
    return record


def main():
    (OUT/"replays").mkdir(parents=True,exist_ok=True)
    files=[STUDY/f"screen-{i}/challenger"/f"match-{s}.json" for i,seeds in enumerate(read(STUDY/"design.json")["screen"],1) for s in seeds]
    frozen_json(OUT/"design.json",dict(fixtures=list(map(str,files)),tick_horizon=HORIZON,cooldown=COOLDOWN,
        method="Test every prospective defensive speed prompt while the match is clean. Compare unchanged play, "
        "an idle input that preserves sprint and heading, a sprint release, and a release followed by sprint "
        "six ticks later. Use the original remaining inputs. Verify each alternative twice and every usual frame. "
        "Measure concessions including those introduced in safe cases, stable regains, and actual travel of @."))
    with ProcessPoolExecutor(2) as pool:
        matches=list(pool.map(fixture,files))
    shots={r["seed"]:r["last_kick"]["tick"] for r in read(SOURCE)["records"] if r["last_kick"] and r["last_kick"]["team"]==1 and r["last_kick"]["action"]=="shot"}
    early=Counter()
    totals={}
    for arm in ("usual","hold_heading","brake","short_brake"):
        r=Counter()
        for match in matches:
            for e in match["events"]:
                base,v=e["arms"]["usual"],e["arms"][arm]
                r.update(cases=1,conceded=v["conceded"],scored=v["scored"],regains=v["regain"] is not None,
                         saved=base["conceded"] and not v["conceded"],introduced=v["conceded"] and not base["conceded"],
                         travel_first_06s=v["travel_first_06s"])
                if arm=="brake" and match["seed"] in shots and base["conceded"]:
                    early.update(shot_with_prior_brake_offer=shots[match["seed"]]>e["tick"],
                                 saved_shot=shots[match["seed"]]>e["tick"] and not v["conceded"])
        totals[arm]=r
    result=dict(matches=len(matches),opponent_shots_ending_clean_sheet=len(shots),timing=early,arms=totals)
    save(OUT/"results.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
