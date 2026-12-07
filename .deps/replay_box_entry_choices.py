"""Compare five defensive choices at the first visible carry into or toward our box in a possession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import geometry, inside, opening, options
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import WINDOW, metrics
from hard_evals import TRIALS, check, read, signature, verified_game
from learn_when_to_keep_defensive_run import groups
from match_store import save
from shot_preparation import metres


PARENT=TRIALS/"defender-trailing-ball-v1"
OUT=PARENT/"first-control-in-our-box"/"paired-choices"


def fixtures():
    result=groups()
    result["public"]=[PARENT/f"screen-{i}/current"/f"match-{s}.json"
                      for i,seeds in enumerate(read(PARENT/"design.json")["screen"],1) for s in seeds]
    check(len({p.stem for paths in result.values() for p in paths})==200,"Overlapping carry fixtures")
    return result


def fixture(item):
    from football_loop import state
    name,path=item
    dest=OUT/name/path.name
    stamp=dict(match=signature(path),evaluator=signature(Path(__file__)),cue=signature(Path(opening.__code__.co_filename)))
    if dest.exists():
        result=read(dest)
        check(stamp==result["hashes"],"Different carry evaluator or source match")
        return result
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    states=[r["state"] for r in rows]+[g["final_state"]]
    memory={}
    starts={t for t,r in enumerate(rows[:len(rows)-WINDOW+1]) if opening(memory,t,r["state"])}
    events=[]
    if starts:
        fs=dict(g["features"],pressure=True)
        with simulator_slot():
            env,keys,ids=setup(dict(g,features=fs),path)
            try:
                raw=env.reset()[0]
                for t in range(max(starts)+1):
                    if t in starts:
                        s=states[t]
                        check(state(raw,g["view"],fs)==s,"Different native entry position")
                        snapshot=env.get_state()
                        current=[r["reply"] for r in rows[t:t+WINDOW]]
                        buttons=options(s,current[0])
                        arms={}
                        for name_,button in buttons.items():
                            if name_!="usual" and button==current[0]:
                                arms[name_]=arms["usual"]
                                continue
                            inputs=current.copy()
                            inputs[0]=button
                            if button in ("c","b"):
                                inputs[4]=button.upper()
                            runs=[]
                            for _ in range(1 if name_=="usual" else 2):
                                env.set_state(snapshot)
                                runs.append([state(env.step(ids[keys[k]])[0][0],g["view"],fs) for k in inputs])
                            future=runs[-1]
                            check(future==(states[t+1:t+WINDOW+1] if name_=="usual" else runs[0]),"Carry replay failed to repeat")
                            v=metrics(s,future)
                            box_ticks=0
                            for z in future:
                                if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==0:
                                    break
                                box_ticks+=int(z["possession"][0]==1 and inside(metres(z["ball"])))
                            arms[name_]=dict(**v,box_ticks=box_ticks)
                        events.append(dict(seed=g["seed"],tick=t,active=s["active"],carrier=s["possession"][1],
                                           inside=inside(metres(s["ball"])),x=geometry(s,current[0]),buttons=buttons,arms=arms))
                        env.set_state(snapshot)
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    result=dict(seed=g["seed"],hashes=stamp,events=events)
    save(dest,result)
    return result


def main():
    paths=fixtures()
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={name:list(map(str,ps)) for name,ps in paths.items()},
        cue=signature(Path(opening.__code__.co_filename)),evaluator=signature(Path(__file__)),
        method="During a clean sheet, use only observed touches and velocity to detect an opponent carrying into the box "
               "or on course to enter within 0.6 seconds. Compare keeping the current input, switching, a 0.4-second "
               "controlled press, teammate press, and one movement toward the shooting lane. Use identical remaining "
               "inputs through five seconds. Include false alarms. Reproduce the usual native observations and repeat "
               "each alternative twice. Fit and tune on separate seeds, then score the frozen context on both other groups."))
    report={}
    with ProcessPoolExecutor(3) as pool:
        for name,ps in paths.items():
            (OUT/name).mkdir(exist_ok=True)
            games=list(pool.map(fixture,[(name,p) for p in ps]))
            events=[e for r in games for e in r["events"]]
            stats={}
            for arm in ("usual","switch","controlled_press","teammate_press","cover"):
                c=Counter()
                for e in events:
                    v=e["arms"][arm]
                    c.update(ga=int(v["conceded"]),gf=int(v["scored"]),regains=int(v["regain"] is not None),box_ticks=v["box_ticks"])
                stats[arm]=c
            report[name]=dict(matches=len(games),events=len(events),already_in_box=sum(e["inside"] for e in events),choices=stats)
            save(OUT/"results.json",report)
            print(name,report[name],flush=True)


if __name__=="__main__":
    main()
