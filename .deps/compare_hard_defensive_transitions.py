"""Replay the benchmark fixtures and compare how teams respond after a turnover."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from statistics import median

from benchmark_reference_hard import OUT as BENCH
from evaluate_inkling import DIFFICULTIES, simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from play_closing_motion import OUT as MATCHES
from play_crowded_warning import read
from player_context import ACTIONS
from shot_preparation import metres

OUT=BENCH/"transitions"


def trial(job):
    from football_loop import football
    seed,agent=job
    path=OUT/agent/f"seed-{seed}.json"
    if path.exists():return read(path)
    if agent=="inkling":
        source=MATCHES/"screen-1/current"/f"match-{seed}.json"
        game=load_match(source)
        buttons=[row["action"] for row in game["decisions"]]
    else:
        game=read(BENCH/f"seed-{seed}.json")
        buttons=game["actions"]
    with simulator_slot():
        if agent=="inkling":
            env,_,ids=setup(game,source)
        else:
            env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        frames=[]
        try:
            o=env.reset()[0]
            for b in buttons:
                shirt=int(o["active"])
                us=tuple(map(float,metres(o["left_team"][shirt])))
                ball=tuple(map(float,metres(o["ball"])))
                nearest=min(dist(metres(p),ball) for j,p in enumerate(o["left_team"]) if j and o["left_team_active"][j])
                players=[tuple(map(float,metres(p))) for j,p in enumerate(o["left_team"]) if j and o["left_team_active"][j]]
                frames.append(dict(side=int(o["ball_owned_team"]),mode=int(o["game_mode"]),score=tuple(o["score"]),
                    x=ball[0],y=ball[1],shirt=shirt,role=int(o["left_team_roles"][shirt]),near=dist(us,ball),
                    nearest=nearest,behind=us[0]<=ball[0],cover=sum(p[0]<=ball[0] for p in players),
                    action=b if agent=="inkling" else ACTIONS[b]))
                batch,_,done,_=env.step(ids[b] if agent=="inkling" else b)
                o=batch[0]
            assert done and list(o["score"])==game["score"] and len(frames)==3001
        finally:env.close()
    records=[]
    last=None
    for i,f in enumerate(frames):
        if f["mode"]:last=None;continue
        if f["side"]<0:continue
        trigger=last==0 and f["side"]==1
        last=f["side"]
        if not trigger:continue
        window=frames[i:i+101]
        regained=None;box=False;press=False;switched=False;actions=[]
        for age,other in enumerate(window):
            if other["mode"] or other["score"]!=f["score"]:break
            if other["side"]==0:regained=age;break
            if other["side"]==1 and other["x"]<-36 and abs(other["y"])<20:box=True
            if age<10:
                actions.append(other["action"])
                press|=other["action"] in ("pressure","team_pressure","sliding")
                switched|=other["shirt"]!=f["shirt"]
        future=frames[min(i+100,len(frames)-1)]["score"]
        records.append(dict(tick=i,x=f["x"],y=f["y"],role=f["role"],gap=f["near"]-f["nearest"],
            behind=f["behind"],cover=f["cover"],regained=regained,box=box,press=press,switched=switched,
            first=actions[0],ga=bool(future[1]>f["score"][1]),gf=bool(future[0]>f["score"][0])))
    save(path,records)
    return records


def summarize(records):
    recovered=[r["regained"] for r in records if r["regained"] is not None]
    return dict(events=len(records),recovered_3s=sum(t<=30 for t in recovered),recovered_10s=len(recovered),
        into_box=sum(r["box"] for r in records),goal_against_in_10s=sum(r["ga"] for r in records),
        controlled_nearest=sum(r["gap"]<.5 for r in records),median_outfield_cover=median(r["cover"] for r in records),
        median_regain_seconds=median(recovered)/10 if recovered else None,
        first=Counter(r["first"] for r in records),roles=Counter(r["role"] for r in records))


def main():
    seeds=read(BENCH/"design.json")["seeds"]
    results={}
    for agent in ("inkling","reference"):
        (OUT/agent).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for agent in ("inkling","reference"):
            records=[r for game in pool.map(trial,[(s,agent) for s in seeds]) for r in game]
            results[agent]={name:summarize([r for r in records if low<=r["x"]<high])
                            for name,low,high in (("deep",-60,-18),("central",-18,18),("advanced",18,60))}
    save(OUT/"report.json",results)
    for a,rs in results.items():print(a,{k:(r["events"],r["recovered_3s"],r["into_box"],r["goal_against_in_10s"]) for k,r in rs.items()},flush=True)


if __name__=="__main__":
    main()
