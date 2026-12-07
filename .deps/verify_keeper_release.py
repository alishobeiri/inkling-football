"""Verify whether the release button can recall a keeper who moved out automatically."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from random import Random

from defender_before_keeper import race
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from shot_preparation import metres
from test_defender_before_keeper import OUT,archives


def replay(p):
    from football_loop import state
    import numpy as np
    g=load_match(p)
    rows=g["decisions"]
    eligible=[i for i,r in enumerate(rows[:-30]) if r["state"]["active"] and
              metres(r["state"]["ours_direction"][0])[0]>.12 and race(r["state"])]
    if not eligible:
        return
    i=Random(g["seed"]+61).choice(eligible)
    cfg=dict(g["features"],keeper_rush={})
    with simulator_slot():
        env,buttons,ids=setup(dict(g,features=cfg),p)
        try:
            raw=env.reset()[0]
            for r in rows[:i]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,cfg)==rows[i]["state"]
            snap=env.get_state()
            traces={}
            for mode,opening in (("usual",rows[i]["reply"]),("idle","5"),("release","G"),("rush","g")):
                env.set_state(snap)
                trace=[]
                for j in range(20):
                    key=opening if j==0 else rows[i+j]["reply"]
                    obs=env.step(ids[buttons[key]])[0][0]
                    if mode=="usual":
                        assert state(obs,12,cfg)==rows[i+j+1]["state"]
                    trace.append((state(obs,12,cfg),np.asarray(obs["left_team"]).copy(),np.asarray(obs["ball"]).copy()))
                traces[mode]=trace
            same=all(a==b and np.array_equal(x,y) and np.array_equal(k,l)
                     for (a,x,k),(b,y,l) in zip(traces["idle"],traces["release"]))
            movement=max(dist(metres(x[0]),metres(y[0])) for (_,x,_),(_,y,_) in zip(traces["idle"],traces["rush"]))
            assert same
            return dict(seed=g["seed"],tick=i,identical_through_two_seconds=same,
                        positive_control_rush_m=float(movement))
        finally:
            env.close()


if __name__=="__main__":
    paths=list(archives())[:20]
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=[r for r in pool.map(replay,paths) if r]
    report=dict(games_screened=len(paths),eligible=len(records),identical=sum(r["identical_through_two_seconds"] for r in records),
                explicit_rush_moved_keeper_over_05m=sum(r["positive_control_rush_m"]>.5 for r in records))
    save(OUT/"release-check.json",dict(report=report,records=records))
    print(report,flush=True)
