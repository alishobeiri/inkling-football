"""Assign separate outfielders to the carrier and the two most threatening onside runners."""
from itertools import product
from math import dist, hypot

from concession_risk import messages as ranked_messages
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy

METRES = 54.4
GUIDE = ("You control @. We defend the goal on the left. One teammate can pressure the carrier while "
         "another guards each runner. Check who can get there and which lane @ would leave open. "
         "Get between the dangerous runner and our goal, or cut out the pass if the lane is reachable. "
         "Keep the ball carrier in front when you are the last defender. Choose one displayed button.")


def projected(s,team,n,ticks):
    x,y = xy(s[team][n])
    dx,dy = xy(s[team+"_direction"][n])
    return x+ticks*dx,y+ticks*dy


def assignments(s):
    side,carrier = s["possession"]
    active = s["active"]
    if side!=1 or not carrier or not active or s["mode"]!="normal" or not -.91<s["ball"][0]<.19:
        return None
    ball = xy(s["ball"])
    defenders = {n:xy(p) for n,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if n and on}
    if len(defenders)<3 or active not in defenders or dist(defenders[active],ball)*METRES>22:
        return None
    line = min(ball[0],0,sorted(xy(p)[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
    threats = []
    for n,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not n or n==carrier or not on or p[0]<line-.008:
            continue
        px,py = projected(s,"theirs",n,4)
        length = dist(ball,(px,py))*METRES
        if px>ball[0]+.10 or abs(py)*METRES>23 or not 5<length<32:
            continue
        openness = min(dist((px,py),d)*METRES for d in defenders.values())
        value = -hypot(1+px,py)*METRES+.42*min(openness,10)-.17*length
        depth = max(.001,hypot(1+px,py))
        goal_side = px-.052*(1+px)/depth,py-.052*py/depth
        threats.append((value,n,goal_side,(px,py)))
    if not threats:
        return None
    threats = sorted(threats,reverse=True)[:2]
    targets = [projected(s,"theirs",carrier,3),*(v[2] for v in threats)]
    # At most three jobs are assigned. A fourth-best defender cannot improve the minimum.
    future = {n:projected(s,"ours",n,3) for n in defenders}
    costs = [sorted((dist(p,t)*METRES,n) for n,p in future.items())[:len(targets)] for t in targets]
    best = min((sum(cost for cost,n in row),tuple(n for cost,n in row))
               for row in product(*costs) if len({n for cost,n in row})==len(row))[1]
    if active not in best[1:]:
        return None
    presser = best[0]
    my_gap,help_gap = (dist(defenders[n],ball)*METRES for n in (active,presser))
    if help_gap>8 or help_gap>my_gap+.5 or my_gap<3.0:
        return None
    _,runner,mark,run = threats[best.index(active)-1]
    gap = dist(defenders[active],mark)*METRES
    if gap>16 or min(dist(p,run)*METRES for n,p in defenders.items() if n not in (active,presser))<3:
        return None
    # Screen the passer-to-runner segment on the receiver's side.
    lane = tuple(.22*b+.78*r for b,r in zip(ball,run))
    return dict(presser=presser,carrier=carrier,runner=runner,mark=mark,lane=lane,
                head=projected(s,"ours",active,2),my_gap=my_gap,help_gap=help_gap,mark_gap=gap)


def briefing(game,i):
    s = game["decisions"][i]["state"]
    roles = assignments(s)
    if not roles:
        return None
    mode = game["features"]["marking_assignments"]["mode"]
    target = roles["lane" if mode=="lane" else "mark"]
    route = direction(target,roles["head"]) if dist(xy(s["ours"][s["active"]]),target)*METRES>1.2 else "x"
    if route=="x" and not held_key(s):
        route="5"
    original = ranked_messages(game,i)[1]["content"].split("preference is ")[1][0]
    if route==original or route==held_key(s) and original in ("5","r") and (original=="5" or "sprint" in s["sticky"]):
        return None
    labels = {original:KEY_TO_ACTION[original].replace("_"," "),route:
              ("hold position" if route in ("5","x") else "move "+KEY_TO_ACTION[route].replace("_"," "))+
              (" in their passing lane" if mode=="lane" else " on the goal side of the runner")}
    keys = tuple(k for k in ACTION_KEYS if k in labels)
    gap = "within 4 m" if roles["help_gap"]<=4 else "4–8 m away"
    cue = f"A teammate is {gap} from their carrier. @ can guard a different, onside runner. "
    return cue+" | ".join(f"{k}={labels[k]}" for k in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["marking_assignments"]["system"]),
                dict(role="user",content=cue[0])]
