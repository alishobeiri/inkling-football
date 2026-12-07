"""Compare a defender's requested direction release with keeping the sprint on its present course."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_box_cover_evals import lane_cover
from hard_danger_receipt_evals import metrics
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import M, metres


OUT = TRIALS/"release-direction-in-a-defensive-run-v1"
HORIZON = 120


def qualifies(s, usual):
    n, (side, opponent) = s["active"], s["possession"]
    bx, by = metres(s["ball"])
    return (usual=="x" and n and side==1 and opponent>0 and s["mode"]=="normal" and s["score"][1]==0
            and "sprint" in s["sticky"] and held_key(s) and M+bx<33 and abs(by)<22
            and dist(metres(s["ours"][n]), (bx, by))<14)


def describe(rows, tick):
    s=rows[tick]["state"]
    n=s["active"]
    owner=s["possession"][1]
    carrier=metres(s["theirs"][owner])
    me=metres(s["ours"][n])
    heading=held_key(s)
    past=s
    for j in range(tick-1,max(-1,tick-6),-1):
        z=rows[j]["state"]
        if z["active"]!=n or z["possession"]!=s["possession"] or z["mode"]!="normal":
            break
        past=z
    age=past["steps_left"]-s["steps_left"]
    gap=dist(me,carrier)
    change=dist(metres(past["ours"][n]),metres(past["theirs"][owner]))-gap
    covered=lane_cover(s,owner)
    toward=dist(carrier,(-M,0))-dist(projected(s,"theirs",owner,4),(-M,0))
    relatives="goal-side of" if me[0]<carrier[0] else "upfield of"
    history=(f"The gap was {gap+change:.1f} m {age/10:.1f} s ago. " if age else "")
    text=(f"Their #{owner} is {M+carrier[0]:.1f} m from our goal line and {abs(carrier[1]):.1f} m wide. "
          f"@ #{n} is sprinting {KEY_TO_ACTION[heading].replace('_',' ')}, {gap:.1f} m from the carrier, "
          f"{relatives} him. {history}At their current speeds the gap in 0.4 s is "
          f"{dist(projected(s,'ours',n,4),projected(s,'theirs',owner,4)):.1f} m. "
          f"Shooting lane covered by {covered}. "
          f"5=keep current sprint and heading | x=release direction now, sprint remains held")
    return dict(text=text, gap=gap, closing=change, seconds=age/10, projected_goalward=toward, cover=covered)


def replay(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    stamp=signature(path)
    if dest.exists():
        check(read(dest)["source"]==stamp,"Changed fixture")
        return
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    starts=[]
    for i,r in enumerate(rows[:len(rows)-HORIZON+1]):
        if (not starts or i-starts[-1]>=HORIZON) and qualifies(r["state"],r["reply"]):
            starts.append(i)
    cases=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t in range(starts[-1]+1):
                    if t in starts:
                        s=rows[t]["state"]
                        check(state(raw,12,g["features"])==s,"Different starting field")
                        snapshot=env.get_state()
                        expected=[r["state"] for r in rows[t+1:t+HORIZON+1]]
                        if len(expected)<HORIZON:
                            expected.append(g["final_state"])
                        arms={}
                        for k in ("x","5","5"):
                            env.set_state(snapshot)
                            future=[state(env.step(ids[keys[key]])[0][0],12,g["features"])
                                    for key in [k,*(r["reply"] for r in rows[t+1:t+HORIZON])]]
                            if k=="x" or k in arms:
                                check(future==expected,"Release or repeat failed native replay")
                            expected=future
                            arms[k]={str(h):metrics(s,future[:h]) for h in (50,120)}
                        cases.append(dict(tick=t,visible=describe(rows,t),arms=arms))
                        env.set_state(snapshot)
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    save(dest,dict(source=stamp,seed=g["seed"],events=cases))


def grade(records, key):
    tally=Counter()
    for e in records:
        answer=key(e)
        tally.update(cases=1,changed=int(answer!="x"))
        for h,v in e["arms"][answer].items():
            tally.update({h+"_ga":int(v["conceded"]),h+"_gf":int(v["scored"]),h+"_regains":int(v["regain"] is not None)})
    return tally


def main():
    sets=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),method=
        "While still keeping a clean sheet, sample the first open-play direction release in each disjoint "
        "twelve-second window when our sprinting outfielder is within 14 m of their carrier in the central "
        "defensive third. Change only the first input, repeat the full native state sequence, score goals "
        "and three-tick possession regains at five and twelve seconds. First examine eighty training games, "
        "then separate tuning and testing groups. Offer the two physical choices to Inkling using only the "
        "current pitch and at most half a second of prior motion."))
    with ProcessPoolExecutor(3) as pool:
        for group,paths in sets.items():
            (OUT/group).mkdir(exist_ok=True)
            list(pool.map(replay,[(group,p) for p in paths]))
            events=[e for p in paths for e in read(OUT/group/p.name)["events"]]
            report={k:grade(events,lambda e,key=k:key) for k in ("x","5")}
            save(OUT/(group+"-native.json"),report)
            print(group,report,flush=True)


if __name__=="__main__":
    main()
