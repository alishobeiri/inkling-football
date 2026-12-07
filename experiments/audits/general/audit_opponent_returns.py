"""Count opponent give-and-gos and goals in the same possession from recorded native matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX, groups
from match_store import load_match,save
from tactical_context import xy

OUT=BOX.parent/"opponent-return-runs"


def inspect(path):
    game=load_match(path)
    states=[r["state"] for r in game["decisions"]]+[game["final_state"]]
    plays=[]
    attack=[]
    def finish(goal=None):
        for j,first in enumerate(attack[:-1]):
            second=attack[j+1]
            passer,receiver=first["shirt"],second["shirt"]
            kick,receive=first["end"],second["start"]
            if not passer or not receiver or receive-kick>32:
                continue
            s=states[receive]
            ball=xy(s["ball"])
            runner=xy(s["theirs"][passer])
            length=dist(xy(states[kick]["ball"]),ball)*54.4
            if length<4 or ball[0]>.32:
                continue
            third=attack[j+2] if j+2<len(attack) else None
            returned=bool(third and third["shirt"]==passer and third["start"]-receive<=55)
            if returned:
                returned=dist(ball,xy(states[third["start"]]["ball"]))*54.4>=4
            mark=dist(xy(s["ours"][s["active"]]),runner)*54.4
            gain=(xy(states[kick]["theirs"][passer])[0]-runner[0])*54.4
            plays.append(dict(seed=game["seed"],kick=kick,receive=receive,passer=passer,receiver=receiver,
                depth=(1+ball[0])*54.4,mark=mark,forward=(ball[0]-runner[0])*54.4,gain=gain,
                runner_motion=-s["theirs_direction"][passer][0]*54.4,returned=returned,
                next_touch=third["start"] if returned else None,goal=goal if goal and goal-receive<=150 else None))
    for i,s in enumerate(states):
        if i and s["score"]!=states[i-1]["score"]:
            finish(i if s["score"][1]>states[i-1]["score"][1] else None)
            attack=[]
        side,n=s["possession"]
        if s["mode"]!="normal" or side==0:
            if attack:
                finish()
                attack=[]
        elif side==1:
            if not attack or attack[-1]["shirt"]!=n:
                attack.append(dict(shirt=n,start=i,end=i))
            else:
                attack[-1]["end"]=i
    finish()
    return game["score"][1],plays


def metrics(events):
    goals=set()
    count=Counter()
    for c in events:
        count["passes"]+=1
        count["returned"]+=c["returned"]
        if c["returned"] and c["goal"]:
            goals.add((c["seed"],c["goal"]))
    return dict(count,distinct_goals_after_return=len(goals))


def main():
    OUT.mkdir(exist_ok=True)
    cohorts={"archive":fixtures(),"separate":groups()["test"]}
    assert len({p.name for ps in cohorts.values() for p in ps})==sum(map(len,cohorts.values()))
    for name,paths in cohorts.items():
        events=[]
        conceded=0
        with ProcessPoolExecutor(max_workers=4) as pool:
            for ga,found in pool.map(inspect,paths):
                conceded+=ga
                events.extend(found)
        filters={"all":events,
                 "ahead_and_moving":[c for c in events if c["forward"]>0 and c["runner_motion"]>.09],
                 "near_marker":[c for c in events if c["forward"]>0 and c["runner_motion"]>.09 and c["mark"]<=12]}
        report={k:metrics(v) for k,v in filters.items()}
        save(OUT/(name+".json"),dict(matches=len(paths),conceded=conceded,counts=report,plays=events))
        print(name,len(paths),conceded,report,flush=True)


if __name__=="__main__":
    main()
