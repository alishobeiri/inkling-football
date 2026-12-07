"""Track the same shirt across the first three native steps after an open-play turnover."""
from collections import Counter
from math import hypot
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_store import load_match, save
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION

QUAL = ROOT/"runs/staged-reliability/medium/20261202T084640381936Z"
OUT = ROOT/"runs/tinker-imitation/concession-risk/turnover-first-steps"
DIRS = dict(zip("63214789", ((1,0),(.707,.707),(0,1),(-.707,.707),(-1,0),(-.707,-.707),(0,-1),(.707,-.707))))


def metres(pair):
    return pair[0]*54.4, pair[1]*83.6


def bearing_velocity(p, q, v):
    x, y = q[0]-p[0], q[1]-p[1]
    return (v[0]*x+v[1]*y)/max(.001,hypot(x,y))


def lane_distance(p, b):
    dx, dy = -54.4-b[0], -b[1]
    f = min(1,max(0,((p[0]-b[0])*dx+(p[1]-b[1])*dy)/max(.001,dx*dx+dy*dy)))
    return hypot(p[0]-b[0]-f*dx,p[1]-b[1]-f*dy)


def events(g):
    rows = g["decisions"]
    prior = None
    goals = [i for i in range(1,len(rows)) if rows[i]["state"]["score"][1]>rows[i-1]["state"]["score"][1]]
    for i, row in enumerate(rows[:-3]):
        s = row["state"]
        if s["mode"]!="normal" or (i and s["score"]!=rows[i-1]["state"]["score"]):
            prior = None
        if s["mode"]!="normal":
            continue
        side = s["possession"][0]
        last = prior
        if side!=-1:
            prior = side
        if side!=1 or last!=0:
            continue
        n = s["active"]
        end = rows[i+3]["state"]
        if n==0 or any(r["state"]["mode"]!="normal" or r["state"]["score"]!=s["score"] for r in rows[i:i+4]):
            continue
        ball = metres(s["ball"])
        origin = metres(s["ours"][n])
        finish = metres(end["ours"][n])
        stable = all(r["state"]["active"]==n for r in rows[i:i+4])
        held = held_key(s)
        k = row["reply"]
        heading = k if k in DIRS else None if k=="x" else held
        distance = hypot(ball[0]-origin[0],ball[1]-origin[1])
        travel = (finish[0]-origin[0],finish[1]-origin[1])
        change = bearing_velocity(origin, ball, travel)
        lm = lane_distance(origin,ball)-lane_distance(finish,ball)
        near = min(hypot(x-ball[0],y-ball[1]) for j,p in enumerate(s["ours"]) if j not in (0,n) and s["ours_active"][j] for x,y in [metres(p)])
        yield dict(seed=g["seed"],tick=i,shirt=n,stable=stable,new_shirt=rows[i-1]["state"]["active"]!=n,
                   gap=round(distance,2),goal_side=origin[0]<=ball[0],support_gap=round(near,2),
                   held=held,button=k,first_toward=heading is not None and bearing_velocity(origin,ball,DIRS[heading])>.25,
                   held_away=held is not None and bearing_velocity(origin,ball,DIRS[held])<-.25,
                   first_away=heading is not None and bearing_velocity(origin,ball,DIRS[heading])<-.25,
                   momentum=round(bearing_velocity(origin,ball,metres(s["ours_direction"][n])),3),
                   movement=round(change,3),lane_gain=round(lm,3),away=change<-.25,
                   actions=[r["action"] for r in rows[i:i+6]],next_goal=min((t-i for t in goals if t>=i),default=None))


def totals(cases):
    stable=[r for r in cases if r["stable"] and r["gap"]>=1]
    a=[r for r in stable if r["away"]]
    return dict(turnovers=len(cases),eligible=len(stable),away=len(a),toward=sum(r["movement"]>.25 for r in stable),
                little_radial_motion=sum(abs(r["movement"])<=.25 for r in stable),
                away_already_moving=sum(r["momentum"]<-.05 for r in a),
                away_first_toward=sum(r["first_toward"] for r in a),away_first_away=sum(r["first_away"] for r in a),
                away_held_away=sum(r["held_away"] for r in a),away_lane_improved=sum(r["lane_gain"]>.25 for r in a),
                away_lane_worsened=sum(r["lane_gain"]<-.25 for r in a),away_new_shirt=sum(r["new_shirt"] for r in a),
                away_first_actions=Counter(r["actions"][0] for r in a))


if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else QUAL
    cases=[r for p in sorted(root.glob("match-*.json")) for r in events(load_match(p))]
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(matches=len(list(root.glob("match-*.json"))),definition="First opponent touch after our open-play possession, allowing intervening loose ticks and resetting on a restart or score. Track the same controlled outfielder continuously for 0.3 seconds. Exclude starts less than one metre from the ball. Away is over 0.25 m of the shirt's own displacement projected away from the initial ball position. Lane gain measures approach to the original carrier-to-goal segment.",counts=totals(cases),events=cases)
    save(OUT/(root.name+"-audit.json"),report)
    print(report["counts"])
