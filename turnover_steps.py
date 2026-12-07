"""Give the controlled outfielder an immediate turn when their attacking run carries past a turnover."""
from math import hypot

from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import KEYS, direction, xy

GUIDE = (
    "You control @. Our goal is left. Possession has just changed. A held movement button stays on "
    "through idle and sprint. Turning the body takes time. If you can contest their next touch, "
    "turn toward it now. When a teammate can get there first, take the inside passing lane. "
    "If you already cover that lane, protect your position. Reply with one displayed button."
)
VECTORS = dict(zip(KEYS, ((1,0),(.707,.707),(0,1),(-.707,.707),(-1,0),(-.707,-.707),(0,-1),(.707,-.707))))


def recent_loss(rows, index):
    # Bound this cue to the first half second of an actual opponent possession.
    first = index
    for j in range(index-1, max(-1,index-41), -1):
        past = rows[j]["state"]
        if past["mode"] != "normal" or past["score"] != rows[index]["state"]["score"]:
            return False
        side = past["possession"][0]
        if side == 0:
            return index-first < 5
        if side == 1:
            first = j
            if index-first >= 5:
                return False
    return False


def component(vector, origin, target):
    dx, dy = target[0]-origin[0], target[1]-origin[1]
    return (vector[0]*dx+vector[1]*dy)/max(.001,hypot(dx,dy))


def imminent_touch(rows,index):
    s = rows[index]["state"]
    bx,by = xy(s["ball"])
    if s["ball"][2] > 1.2 or s["ball_direction"][2] > .1:
        return None
    n = s["active"]
    mx,my = xy(s["ours"][n])
    if hypot(mx-bx,my-by)*54.4 > 10:
        return None
    for j in range(index-1,max(-1,index-26),-1):
        past = rows[j]["state"]
        if past["mode"] != "normal" or past["score"] != s["score"] or past["possession"][0] == 1:
            return None
        if past["possession"][0] == 0:
            break
    else:
        return None
    bv = xy(s["ball_direction"])
    nearest = sorted((hypot(x-bx,y-by),i,x,y) for i,p in enumerate(s["theirs"])
                     if i and s["theirs_active"][i] for x,y in [xy(p)])[:3]
    for dt in (1,2,3,4):
        px,py = bx+dt*bv[0],by+dt*bv[1]
        for _,i,x,y in nearest:
            vx,vy = xy(s["theirs_direction"][i])
            if hypot(x+dt*vx-px,y+dt*vy-py)*54.4 > 1.35:
                continue
            distances = {}
            for j,p in enumerate(s["ours"]):
                if s["ours_active"][j]:
                    ox,oy = xy(p)
                    ux,uy = xy(s["ours_direction"][j])
                    distances[j] = hypot(ox+dt*ux-px,oy+dt*uy-py)*54.4
            if 2 <= distances[n] <= 5 and distances[n] <= min(distances.values())+.6:
                return i,(px,py)
    return None


def _briefing(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    n = s["active"]
    side, carrier = s["possession"]
    scope = game["features"].get("turnover_steps",{}).get("scope","all")
    if side == 0 or s["mode"] != "normal" or n == 0:
        return None
    forecast = None
    if side == -1:
        if scope not in ("anticipate","openings"):
            return None
        forecast = imminent_touch(rows,index)
        if forecast is None:
            return None
        carrier,_ = forecast
    elif not recent_loss(rows,index):
        return None
    pos, ball = xy(s["ours"][n]), xy(s["ball"])
    gap = 54.4*hypot(pos[0]-ball[0],pos[1]-ball[1])
    velocity = xy(s["ours_direction"][n])
    if not 1 <= gap <= 28 or component(velocity,pos,ball)*54.4 >= -.05:
        return None
    nearby = min((54.4*hypot(x-ball[0],y-ball[1]) for i,p in enumerate(s["ours"])
                  if i not in (0,n) and s["ours_active"][i] for x,y in [xy(p)]),default=100.)
    vx, vy = xy(s["theirs_direction"][carrier])
    ahead = (max(-.99,min(.99,ball[0]+3*vx)), max(-.63,min(.63,ball[1]+3*vy)))
    if forecast:
        ahead = forecast[1]
    contest = gap <= 8 and gap <= nearby+1
    if scope in ("duel","anticipate") or forecast:
        if not contest or hypot(pos[0]-ahead[0],pos[1]-ahead[1])*54.4 > 5:
            return None
    if contest:
        target = ahead
    else:
        # Cover the route to our goal, at the defender's own depth when already goal-side.
        depth = min(.45,max(.065,ahead[0]-pos[0]))
        goal_dist = hypot(ahead[0]+1,ahead[1])
        fraction = min(1,depth/max(goal_dist,.001))
        target = (ahead[0]-(1+ahead[0])*fraction, ahead[1]*(1-fraction))
    held = held_key(s)
    at_lane = not contest and hypot(pos[0]-target[0],pos[1]-target[1])*54.4 < 1.25
    if at_lane:
        if not held:
            return None
        turn = "x"
    else:
        turn = direction(target, (pos[0]+velocity[0],pos[1]+velocity[1]))
        if turn not in VECTORS or turn==held:
            return None
    from concession_risk import messages as ranked_messages
    base = ranked_messages(game,index)[-1]["content"].split("preference is ")[1][0]
    base_heading = base if base in VECTORS else held if base in ("5","r","R","d","D") else None
    if not base_heading or component(VECTORS[base_heading],pos,ball) >= -.20:
        return None
    if not at_lane and component(VECTORS[base_heading],pos,target) >= -.20:
        return None
    options = {base:KEY_TO_ACTION[base].replace("_"," ")+", moving away from the ball",
               turn:"release movement to hold the lane" if at_lane else
                    KEY_TO_ACTION[turn].replace("_"," ")+(" toward their next touch" if contest else " to cover the inside lane")}
    keys = sorted(options,key=ACTION_KEYS.index)
    opening = "Loose ball. Their player is on course to reach it first." if forecast else "Their ball."
    cue = (opening+" @ is still running away. "+
           ("You can challenge the next touch." if contest else
            "You already cover the inside lane." if at_lane else
            "A teammate is closer to the ball." if nearby < gap else "The carrier is beyond immediate reach."))
    return cue+" "+" | ".join(f"{k}={options[k]}" for k in keys), keys


def briefing(game,index):
    cue = _briefing(game,index)
    if cue is None:
        return None
    allowed = game["features"].get("turnover_steps",{}).get("opening")
    if allowed is None:
        return cue
    def kind(c):
        return "forecast" if c[0].startswith("Loose ball.") else "contest" if "challenge the next touch" in c[0] else "screen"
    if kind(cue) != allowed:
        return None
    # Match the first decision of each cluster used by the paired-button study.
    for j in range(max(0,index-15),index):
        if _briefing(game,j) is not None:
            return None
    return cue


def messages(game,index):
    cue = briefing(game,index)
    if cue is not None:
        return [dict(role="system",content=game["features"]["turnover_steps"]["system"]),
                dict(role="user",content=cue[0])]
