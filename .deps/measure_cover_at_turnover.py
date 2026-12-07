"""Measure the open route to goal on the opposition's first controlled touch after an own-half loss."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_defensive_choices import scoring_attacks
from audit_last_control import losses
from fit_recovery_sequence import OUT
from match_store import load_match, save
from tactical_context import xy


def profile(g):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    scored={e["tick"] for e in scoring_attacks(g)[0]}
    out=defaultdict(Counter)
    for e in losses(g):
        if rows[e["last_control"]]["state"]["ball"][0]>=0:
            continue
        s=rows[e["lost"]]["state"]
        x,y=xy(s["ball"])
        gx,gy=-1-x,-y
        norm=gx*gx+gy*gy
        if norm < 1e-6:
            continue
        coverage=0
        goal_side=0
        for j,p in enumerate(s["ours"]):
            if j==0 or not s["ours_active"][j]:
                continue
            px,py=xy(p)
            if px>=x:
                continue
            goal_side+=1
            frac=((px-x)*gx+(py-y)*gy)/norm
            if 0<frac<1 and dist((px,py),(x+frac*gx,y+frac*gy))*54.4<=3:
                coverage+=1
        scored_here=e["lost"] in scored
        for label in ("all","open_route" if coverage==0 else "covered_route",
                      "at_most_one_goal_side" if goal_side<=1 else "at_least_two_goal_side"):
            out[label].update(losses=1,goals=scored_here)
    return out


def inspect(path):
    return profile(load_match(path))


if __name__=="__main__":
    result={}
    for stage in ("development","confirmation"):
        result[stage]={}
        with ProcessPoolExecutor(max_workers=3) as pool:
            for mode in ("regular","sequence"):
                totals=defaultdict(Counter)
                for group in pool.map(inspect,sorted((OUT/stage/mode).glob("match-*.json"))):
                    for k,c in group.items():
                        totals[k].update(c)
                result[stage][mode]=totals
        print(stage,result[stage],flush=True)
    save(OUT/"cover-on-their-first-touch.json",dict(explanation="At the opponent's first controlled "
         "touch, count active outfielders between the ball and the centre of our goal within a 3 m "
         "corridor. Also count all outfield teammates whose x position is closer to our goal. "
         "Associations within the policy's own trajectories. Goalkeepers excluded from both.",stages=result))
