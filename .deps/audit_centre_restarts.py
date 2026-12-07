"""Measure the first duel and ensuing score after the opponent puts the ball back in play."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_running_balls import OUT as BALLS,fixtures
from match_store import load_match,save
from tactical_context import xy

OUT=BALLS.parent/"defend-centre-restart"


def sequences(g):
    rs=g["decisions"]
    states=[r["state"] for r in rs]+[g["final_state"]]
    start=[0]+[j for j in range(1,len(states)) if states[j]["score"]!=states[j-1]["score"]]
    for i in start:
        cent=next((j for j in range(i,min(len(rs),i+28)) if max(abs(a) for a in states[j]["ball"][:2])<.006),None)
        if cent is None:continue
        st=states[cent]
        near=[min(dist(xy(p),(0,0))*54.4 for p,on in zip(st[team],st[team+"_active"]) if on)
              for team in ("ours","theirs")]
        first=next((j for j in range(cent,min(cent+32,len(rs))) if states[j]["possession"][0]!=-1),None)
        if first is None:continue
        side=states[first]["possession"][0]
        goal=next((j for j in start if j>i),len(rs))
        end=min(goal,len(rs),cent+200)
        regain=next((t for t in range(first+1,end) if states[t]["possession"][0]!=-1 and states[t]["possession"][0]!=side),None)
        if goal>cent+200:goal=None
        else:goal=states[end]["score"] if goal<len(rs) else None
        yield dict(seed=g["seed"],start=cent,first=first,first_side=side,geometry_side=int(near[1]<near[0]),
                   first_owner=states[first]["possession"][1],initial_shirt=st["active"],first_button=rs[cent]["reply"],
                   initial_our_m=near[0],initial_their_m=near[1],regain=None if regain is None else regain-cent,
                   scored=int(goal is not None and goal[0]>st["score"][0]),conceded=int(goal is not None and goal[1]>st["score"][1]))


def metrics(cases):
    opp=[c for c in cases if c["first_side"]==1]
    return dict(centres=len(cases),correct_kicking_team=sum(c["geometry_side"]==c["first_side"] for c in cases),
                their_starts=len(opp),won_ball_3s=sum(c["regain"] is not None and c["regain"]<=30 for c in opp),
                goals_scored_20s=sum(c["scored"] for c in opp),goals_conceded_20s=sum(c["conceded"] for c in opp),
                first_carriers=Counter(c["first_owner"] for c in opp))


def load(p):
    return list(sequences(load_match(p)))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases=[c for cs in pool.map(load,fixtures()) for c in cs]
    report=metrics(cases)
    save(OUT/"audit.json",dict(metrics=report,cases=cases))
    print(report,flush=True)
