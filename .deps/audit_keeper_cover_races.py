"""Check which defender actually reaches a low ball when the keeper starts advancing."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from match_store import load_match, save
from phase_controls import options
from loose_ball_keeper_cover import forecast
from shot_preparation import metres
from test_hosted_restart_switch import BASE, OUT


def inspect(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    assert not options(g["features"])[2]
    assert all("keeper_rush" not in r["state"]["sticky"] and r.get("reply") not in ("g","G") for r in rows)
    events=[]
    last=-100
    for i,r in enumerate(rows[:-50]):
        s=r["state"]
        if i-last<35 or metres(s["ours_direction"][0])[0]<.12 or not (f:=forecast(rows,i)):
            continue
        last=i
        stop=next((j for j in range(i+1,i+51) if rows[j]["state"]["score"]!=s["score"] or
                   rows[j]["state"]["mode"]!="normal"),i+51)
        near=False; claimant=None
        for j in range(i+1,min(i+21,stop)):
            after=rows[j]["state"]
            if j<=i+12 and after["ball"][2]<=1.4 and dist(metres(after["ours"][f["shirt"]]),metres(after["ball"]))<=2.5:
                near=True
            if claimant is None and after["possession"][0]==0:
                claimant=after["possession"][1]
        events.append(dict(seed=g["seed"],tick=i,active=s["active"],forecast=f,within_2_5m=near,
                           first_home_owner=claimant,conceded_5s=rows[i+50]["state"]["score"][1]>s["score"][1]))
    return events


def totals(events):
    return dict(spells=len(events),selected_keeper=sum(r["active"]==0 for r in events),
                defender_within_2_5m=sum(r["within_2_5m"] for r in events),
                named_defender_won=sum(r["first_home_owner"]==r["forecast"]["shirt"] for r in events),
                other_outfielder_won=sum(r["first_home_owner"] not in (None,0,r["forecast"]["shirt"]) for r in events),
                keeper_won=sum(r["first_home_owner"]==0 for r in events),
                no_team_recovery_2s=sum(r["first_home_owner"] is None for r in events),
                goals_against_5s=sum(r["conceded_5s"] for r in events))


if __name__=="__main__":
    directory=OUT/"keeper-cover"
    directory.mkdir(exist_ok=True)
    for name in ("development","confirmation"):
        paths=sorted((BASE/name/"danger_read").glob("match-*.json"))
        assert len(paths)==20
        with ProcessPoolExecutor(max_workers=3) as pool:
            events=[r for records in pool.map(inspect,paths) for r in records]
        stats={k:totals(v) for k,v in (("all",events),("loose",[r for r in events if r["forecast"]["loose"]]),
              ("selected",[r for r in events if r["active"]==0]))}
        save(directory/(name+".json"),dict(games=len(paths),stats=stats,events=events))
        print(name,stats,flush=True)
