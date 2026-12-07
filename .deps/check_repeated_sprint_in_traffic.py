"""Isolate a redundant sprint request at speed while a marker closes the carrier."""
from concurrent.futures import ProcessPoolExecutor
from random import Random

from compare_box_receiver_handoffs import OUT as PARENT, source_paths
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from sprint_contested_touch import closing_distances

OUT=PARENT/"repeated-sprint-under-pressure"


def sample(g):
    rows=g["decisions"]
    cases=[]
    last=-100
    for i,r in enumerate(rows[:-20]):
        s=r["state"]
        if i-last<20 or r["reply"]!="r" or "sprint" not in s["sticky"]:
            continue
        gaps=closing_distances(s)
        if gaps is None:
            continue
        last=i
        cases.append((i,*gaps))
    return Random(g["seed"]+8233).choice(cases) if cases else None


def one(path):
    from football_loop import state
    game=load_match(path);opening=sample(game)
    if not opening:
        return
    i,gap,future=opening
    rows=game["decisions"];fs=game["features"];start=rows[i]["state"]
    results={}
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            obs=env.reset()[0]
            for r in rows[:i]:
                obs=env.step(ids[r["action"]])[0][0]
            assert state(obs,12,fs)==start
            snap=env.get_state()
            for mode,key in (("keep","r"),("ease","R")):
                env.set_state(snap)
                lost=None;stop=None;touches=0
                for tick in range(1,21):
                    obs=env.step(ids[keys[key if tick==1 else "5"]])[0][0]
                    s=state(obs,12,fs)
                    if tick==1 and s["mode"]=="normal" and s["score"]==start["score"]:
                        assert ("sprint" in s["sticky"])==(mode=="keep")
                    if stop is None and (s["mode"]!="normal" or s["score"]!=start["score"]):
                        stop=tick
                    if not stop and lost is None and s["possession"][0]==1:
                        lost=tick
                    if not lost and not stop and s["possession"][0]==0:
                        touches+=1
                results[mode]=dict(loss=lost,stoppage=stop,owned_ticks=touches)
        finally:
            env.close()
    return dict(seed=game["seed"],tick=i,shirt=start["active"],current_gap=gap,projected_gap=future,arms=results)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    paths=source_paths()
    frozen_json(OUT/"design.json",dict(seeds=[p.stem for p in paths],method=
        "One option sampled per archived medium game using observations and the existing sprint request. "
        "Only when sprint is already held, the outfielder controls the ball in our half within 2.5 m and "
        "the nearest opponent is within 4 m, projected within 2.5 m and closing. Compare keep-sprint with "
        "release-sprint from the restored native state. Both retain direction and receive no further input for "
        "two seconds. This is a physics diagnostic. Measure opponent control before a stoppage and our "
        "uninterrupted controlled ticks. Use archived games separately from the matches that identified the issue."))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for r in pool.map(one,paths) if r is not None]
    totals={m:dict(opponent_within_1s=sum((r["arms"][m]["loss"] or 21)<=10 for r in rows),
             opponent_within_2s=sum(r["arms"][m]["loss"] is not None for r in rows),
             stopped=sum(r["arms"][m]["stoppage"] is not None for r in rows),
             controlled_ticks=sum(r["arms"][m]["owned_ticks"] for r in rows)) for m in ("keep","ease")}
    save(OUT/"probe.json",dict(games=len(paths),eligible=len(rows),totals=totals,records=rows))
    print(len(rows),totals,flush=True)
