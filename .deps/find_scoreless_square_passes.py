"""Identify onside square passes where a teammate would have a better shooting angle at 0–0."""
from collections import Counter
from math import atan2, dist
from random import Random

from match_store import load_match, save
from onside_passing import margin
from passing_targets import held_key
from play_first_touch_context import GROUPS, CONFIRM, OUT as PRIOR
from short_pass_projection import projected, ranked_receivers
from shot_preparation import metres
from tactical_context import direction
from test_contact_refresh import OUT as STUDY

OUT = STUDY / "square-pass"
HORIZON = 90


def goal_angle(point):
    x, y = point
    depth = max(.05, 54.4-x)
    return atan2(3.66-y, depth)-atan2(-3.66-y, depth)


def clearance(start, end, opponents):
    vx, vy = end[0]-start[0], end[1]-start[1]
    length = max(.01, vx*vx+vy*vy)
    gaps = []
    for x, y in opponents:
        t = ((x-start[0])*vx + (y-start[1])*vy)/length
        if .06 < t < 1.2:
            t = min(1, t)
            gaps.append(dist((x,y), (start[0]+t*vx,start[1]+t*vy)))
    return min(gaps, default=30.)


def option(rows, i):
    state = rows[i]["state"]
    n = state["active"]
    if (not n or state["score"] != [0,0] or state["mode"] != "normal" or state["possession"] != [0,n]
            or state["ball"][0] < .50):
        return
    src = metres(state["ours"][n])
    if abs(src[1]) < 6 or dist(src,(54.4,0)) > 32:
        return
    for old in reversed(rows[max(0,i-7):i]):
        if old["state"]["mode"] != "normal" or old["state"]["possession"] != [0,n]:
            break
        if old.get("reply") in ("s","p","h","l"):
            return
    opponents = [projected(state,"theirs",j,t) for j,on in enumerate(state["theirs_active"]) if on for t in (0,3)]
    candidates = []
    for j, on in enumerate(state["ours_active"]):
        if not on or j in (n,0) or margin(state,j) > -.5:
            continue
        to = projected(state, "ours", j, 4)
        length = dist(src, to)
        if (not 5 <= length <= 25 or abs(src[1])-abs(to[1]) < 3 or
                not -10 <= to[0]-src[0] <= 6 or dist(to,(54.4,0))>23):
            continue
        gain = goal_angle(to)-goal_angle(src)
        space = min(dist(to, p) for p in opponents)
        lane = clearance(src,to,opponents)
        if gain < .045 or lane < 1.3 or space < 2.3:
            continue
        aim = direction(to,src)
        if ranked_receivers(state,aim,2,8)[0][1] != j:
            continue
        candidates.append((gain, min(10,space), j, aim, lane, length))
    if candidates:
        gain, space, j, aim, lane, length = max(candidates)
        return dict(target=j, heading=aim, aligned=held_key(state)==aim, angle_gain=round(gain,3),
                    receiver_space=round(space,2), lane=round(lane,2), distance=round(length,1))


def samples(game):
    rows=game["decisions"]; alternatives=[]
    for i,row in enumerate(rows[:-HORIZON]):
        if sum(row["state"]["score"]):
            break
        if (offered := option(rows,i)):
            alternatives.append((i,offered))
    Random(48041+game["seed"]).shuffle(alternatives)
    selected={}
    for i,f in alternatives:
        if all(abs(i-j)>=HORIZON for j in selected):
            selected[i]=f
            if len(selected)>=4:break
    return selected


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    by_group={}
    for name,groups in (("exploration",GROUPS),("holdout",CONFIRM)):
        records=[];counts=Counter()
        for group,seeds in groups.items():
            for seed in seeds:
                path = PRIOR/group/"coached"/f"match-{seed}.json"
                game=load_match(path)
                cases=samples(game)
                counts["available_fixtures"]+=bool(cases)
                for i,f in sorted(cases.items()):
                    key=game["decisions"][i]["reply"]
                    counts.update(cases=1, originally_shot=key=="s", aligned=f["aligned"], currently_short=key=="p")
                    records.append(dict(seed=seed,tick=i,original=key,**f))
        by_group[name]=dict(counts=counts,records=records)
    save(OUT/"opportunities.json",by_group)
    print({k:v["counts"] for k,v in by_group.items()},flush=True)


if __name__=="__main__":
    main()
