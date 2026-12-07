"""Measure who could reach the ball in the five seconds before each goal against."""
from concurrent.futures import ProcessPoolExecutor
from math import dist

from loose_ball_keeper_cover import forecast
from match_store import load_match, save
from phase_controls import options
from shot_preparation import metres
from test_restart_mark_full_transfer import OUT


def inspect(path):
    game=load_match(path)
    rows=game["decisions"]+[dict(state=game["final_state"])]
    assert not options(game["features"])[2]
    assert not any(r.get("reply") in ("g","G") or "keeper_rush" in r["state"]["sticky"] for r in rows)
    events=[]
    for i in range(1,len(rows)):
        s=rows[i]["state"]
        if s["score"][1]==rows[i-1]["state"]["score"][1]:
            continue
        races=[]
        depths=[]
        for j in range(max(0,i-50),i):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=rows[i-1]["state"]["score"]:
                races=[];depths=[]
                continue
            depth=metres(z["ours"][0])[0]+54.4
            depths.append(depth)
            f=forecast(rows,j)
            if f and metres(z["ours_direction"][0])[0]>=.12:
                end=min(i,j+f["ticks"]+4)
                close=min(dist(metres(rows[k]["state"]["ours"][f["shirt"]]),metres(rows[k]["state"]["ball"])) for k in range(j,end+1))
                races.append(dict(tick=j,active=z["active"],defender=f["shirt"],gap=round(close,2),
                                  depth=round(depth,2),ball_m=f["defender_m"],keeper_m=f["keeper_m"]))
        events.append(dict(seed=game["seed"],goal_tick=i,peak_keeper_depth=round(max(depths,default=0),2),races=races))
    return events


if __name__=="__main__":
    paths=sorted((OUT/"development/usual").glob("match-*.json"))
    assert len(paths)==20
    with ProcessPoolExecutor(max_workers=3) as pool:
        events=[e for items in pool.map(inspect,paths) for e in items]
    result=dict(games=len(paths),conceded=len(events),rush_presses=0,
                goals_with_outfield_chance=sum(bool(e["races"]) for e in events),
                goals_with_actual_close_approach=sum(any(r["gap"]<=2.5 for r in e["races"]) for e in events),events=events)
    save(OUT/"keeper-before-goals.json",result)
    print({k:v for k,v in result.items() if k!="events"})
    print([(e["seed"],e["goal_tick"],e["peak_keeper_depth"],len(e["races"])) for e in events])
