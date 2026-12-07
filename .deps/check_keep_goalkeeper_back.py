"""Measure the effect of a short manual keeper call while an outfielder can reach the ball."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
import json

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from loose_ball_keeper_cover import forecast
from match_store import load_match, save
from phase_controls import native_controls, options
from shot_preparation import metres
from test_hosted_restart_switch import BASE
from test_restart_mark_full_transfer import OUT as LAST

OUT=LAST/"keeping-the-keeper-back"
HORIZON=80


def sample(rows,seed):
    spells=[]
    last=-100
    for i,r in enumerate(rows[:-HORIZON]):
        s=r["state"]
        if i-last>=35 and s["active"] and metres(s["ours_direction"][0])[0]>=.12 and (race:=forecast(rows,i)):
            spells.append((i,race["shirt"]))
            last=i
    if spells:
        return Random(seed+120571).choice(spells)


def replay(path):
    from football_loop import football,state
    g=load_match(path);seed=g["seed"];rows=g["decisions"]
    selected=sample(rows,seed)
    if selected is None:return
    t,shirt=selected
    assert not options(g["features"])[2]
    fs=dict(g["features"],keeper_rush={})
    name,ids,_=native_controls(*options(fs));s=rows[t]["state"];score=s["score"]
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    with simulator_slot():
        env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(
            action_set=name,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for r in rows[:t]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,g["view"],fs)==s
            snap=env.get_state()
            arms={}
            for arm in ("usual","no_call","call"):
                env.set_state(snap);peak=metres(s["ours"][0])[0]+54.4
                before=True;first=None;held=None;recall=None
                for j in range(HORIZON):
                    action=rows[t+j]["action"]
                    if arm!="usual" and j in (0,6):
                        action=("keeper_rush" if j==0 else "release_keeper_rush") if arm=="call" else "idle"
                    raw=env.step(ids[action])[0][0]
                    z=state(raw,g["view"],fs)
                    if arm=="usual":assert z==rows[t+j+1]["state"]
                    if j==0:held="keeper_rush" in z["sticky"]
                    if j==6:recall="keeper_rush" not in z["sticky"]
                    before=before and z["mode"]=="normal" and z["score"]==score and first is None
                    if before and j<20:
                        peak=max(peak,metres(z["ours"][0])[0]+54.4)
                        if z["possession"][0]==0:first=z["possession"][1]
                arms[arm]=dict(peak=round(peak,3),first=first,ga=z["score"][1]-score[1],gf=z["score"][0]-score[0],
                               held=held,released=recall)
            assert arms["call"]["released"] and not arms["no_call"]["held"]
            return dict(seed=seed,tick=t,shirt=shirt,arms=arms)
        finally:
            env.close()


def main():
    groups={"earlier":sorted(p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")),
            "recent":sorted((LAST/"development/usual").glob("match-*.json"))}
    assert [len(v) for v in groups.values()]==[40,20]
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(sources={g:list(map(str,p)) for g,p in groups.items()},
        method="Sample one position per match before seeing its outcome with an outfielder forecast within 2.5 m of "
        "the ball, 2 m closer than the keeper and the automatic keeper already advancing. Pair the archived buttons "
        "with a six-tick call and release, and an idle button on the same two frames. All other recorded controls match, "
        "so the idle comparison isolates the call. Count first home recoveries and peak keeper depth within two "
        "seconds of uninterrupted play and goals within eight seconds. Replay ordinary buttons exactly on all frames."))
    for group,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            cases=[r for r in pool.map(replay,paths) if r is not None]
        d={}
        for arm in ("usual","no_call","call"):
            a=[c["arms"][arm] for c in cases]
            d[arm]=dict(n=len(a),outfield_first=sum(v["first"] is not None and v["first"]!=0 for v in a),
                        keeper_first=sum(v["first"]==0 for v in a),named_first=sum(v["first"]==c["shirt"] for v,c in zip(a,cases)),
                        mean_peak_m=round(sum(v["peak"] for v in a)/len(a),2),goals_against=sum(v["ga"] for v in a),
                        goals_for=sum(v["gf"] for v in a),held=sum(v["held"] for v in a))
        save(OUT/(group+".json"),dict(stats=d,cases=cases))
        print(group,d,flush=True)


if __name__=="__main__":main()
