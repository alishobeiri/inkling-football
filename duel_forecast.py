"""Forecast the next touch from live positions and each possible first direction."""
from math import dist,hypot

import numpy as np

from carrier_turn import button_inputs,kinematics
from tactical_context import KEYS,xy
from turnover_steps import VECTORS

GUIDE = ("You control @ in defence. Protect the left goal. Each button is your first action now. "
         "Read both players' momentum and keep a route to goal covered if you cannot win the ball. "
         "When shown, forecasts estimate consequences over the next 1.5 seconds from similar past play. "
         "Choose one displayed action.")

BOARD_GUIDE = ("You control @. Left is our own goal and up is the top touchline. "
               "Compare where the defender and the carrier are going. Stay between the carrier and goal when "
               "the next touch is out of reach. You can step across a reachable touch. Choose one displayed key.")


def close_up(motion):
    """Show both runners on one square grid, with their projected half-second paths."""
    bx, by = motion["to_ball"]
    vx, vy = motion["run"]
    cx, cy = motion["carrier_run"]
    points = [(0., 0., "@"), (bx, by, "o"), (5*vx, 5*vy, "d"), (bx+5*cx, by+5*cy, "a")]
    scale = 1 if max(max(abs(x), abs(y)) for x,y,_ in points) <= 6 else 2
    radius = max(3, max(max(abs(round(x/scale)), abs(round(y/scale))) for x,y,_ in points))
    grid = [["." for _ in range(2*radius+1)] for _ in range(2*radius+1)]
    overlap = []
    for x,y,tag in points:
        row, col = radius+round(y/scale), radius+round(x/scale)
        if grid[row][col] == ".":
            grid[row][col] = tag
        else:
            overlap.append(f"{tag} shares the {grid[row][col]} square")
    board = "\n".join("".join(row) for row in grid)
    key = (f"Each square is {scale} m. @ is you, o is the ball at their feet. "
           "At current velocities in half a second, d is you and a is their next touch.")
    if overlap:
        key += " "+", ".join(overlap)+"."
    return key+"\n"+board+"\n"

def in_range(s):
    side,carrier=s["possession"]
    n=s["active"]
    if s["mode"]!="normal" or side!=1 or not n or not carrier or s["ball"][2]>1.3:
        return False
    ball=xy(s["ball"])
    if not 4<(1+ball[0])*54.4<40 or abs(ball[1])*54.4>24 or s["theirs_direction"][carrier][0]*54.4>=-.06:
        return False
    gap=dist(xy(s["ours"][n]),ball)*54.4
    if not .45<gap<12:
        return False
    closest=min(dist(xy(p),ball)*54.4 for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on)
    return gap<=closest+4


def features(s):
    ball=xy(s["ball"])
    n=s["active"]
    carrier=s["possession"][1]
    me=xy(s["ours"][n])
    runner=xy(s["theirs"][carrier])
    motion=kinematics(s)
    sign=1 if motion["goal_from_ball"][1]>=0 else -1
    def relative(p):
        x,y=xy(p)
        return ((x-ball[0])*54.4,(y-ball[1])*54.4)
    help_pos=min((relative(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (n,0) and on),
                 key=lambda v:hypot(*v))
    u,v=xy(s["ball_direction"])
    extra=[relative(s["theirs"][carrier]),(u*54.4,v*54.4),help_pos]
    x=[]
    for k in KEYS:
        dx,dy=VECTORS[k]
        row=button_inputs(k,motion)
        for a,b in extra:
            row.extend([a,b*sign,a*dx+b*dy,(a*dy-b*dx)*sign])
        row.extend([s["ball"][2],dist(runner,me)*54.4,float(s["ours_roles"][n] in (1,2,3))])
        x.append(row)
    return np.asarray(x,dtype=np.float32)


def forecast(x,params):
    v=np.clip((x-params["mean"])/params["scale"],-6,6)
    for i in range(2):
        v=np.maximum(0,v@params[f"w{i}"]+params[f"b{i}"])
    z=v@params["w2"]+params["b2"]
    z[...,:2]=1/(1+np.exp(-np.clip(z[...,:2],-30,30)))
    return z


def briefing(game, i):
    from box_approach import opening
    from carrier_turn import close_duel
    from opponent_receiver import weights
    from phase_controls import keys_for, options
    from player_context import messages_at
    from sampling_protocol import displayed_keys

    rows = game["decisions"]
    s = rows[i]["state"]
    f = opening(rows, i)
    if f is None or not close_duel(f) or not in_range(s):
        return None
    parent = game["features"].copy()
    config = parent.pop("duel_forecast")
    native = keys_for(*options(parent))
    original_prompt = messages_at(dict(game, features=parent), i)[1]["content"]
    old = tuple(displayed_keys(original_prompt, native))
    expanded = config["style"] in ("all_directions", "expanded_forecast", "board_all")
    keys = tuple(dict.fromkeys((*KEYS, *old))) if expanded else old
    motion = kinematics(s)
    x, y = motion["to_ball"]
    vx, vy = motion["run"]
    cx, cy = motion["carrier_run"]
    screen = "A teammate covers the route to the keeper." if f["lane"] <= 3.5 else "The lane to the keeper is open."
    text = (f"Our goal is left. Positive y points down. The ball is ({x:+.1f},{y:+.1f}) m from @. "
            f"@ runs ({10*vx:+.0f},{10*vy:+.0f}) m/s. The carrier runs ({10*cx:+.0f},{10*cy:+.0f}) m/s, "
            f"{f['depth']:.0f} m from our goal line. {screen} ")
    if config["style"] in ("board_routes","routes_plain"):
        from tactical_context import direction
        gx, gy = motion["goal_from_ball"]
        length = max(1., hypot(gx,gy))
        their_next = (x+5*cx, y+5*cy)
        our_turn = (1.5*vx, 1.5*vy)
        meet = direction(their_next, our_turn)
        cover = direction((their_next[0]+2.5*gx/length, their_next[1]+2.5*gy/length), our_turn)
        keys = tuple(dict.fromkeys((*old, *(k for k in (meet,cover) if k in KEYS))))
    if config["style"].startswith("board_"):
        text = f"The ball is {f['depth']:.0f} m from our goal line. {screen} "+close_up(motion)
    estimates = {}
    if config["style"].endswith("_forecast"):
        estimates = dict(zip(KEYS, forecast(features(s), weights(config["path"], config["sha256"]))))
        if config["style"] == "selective_forecast":
            if "preference is " not in original_prompt:
                return None
            usual = original_prompt.split("preference is ", 1)[1][0]
            if usual not in estimates:
                return None
            def utility(key):
                regain, threat, advance, gap = estimates[key]
                return regain-threat-.15*advance-.08*gap
            safe = [k for k in KEYS if estimates[k][1] <= estimates[usual][1]+.025]
            best = max(safe, key=utility)
            if utility(best)-utility(usual) < .15:
                return None
            keys = (usual, best)
            text += f"The usual route is {usual}. "
        text += ("Movement estimates over 1.5 s give our chance to regain, their chance of a fast goalbound ball "
                 "or a goal, and how far they advance toward goal. ")
    choices = []
    for k in keys:
        label = native[k].replace("_", " ").replace("top", "up").replace("bottom", "down")
        if k in estimates:
            regain, threat, advance, _ = estimates[k]
            label += (f" (regain {5*round(float(regain)*20)}%, threat {5*round(float(threat)*20)}%, "
                      f"advance {max(0.,float(advance)*10):.0f} m)")
        choices.append(f"{k}={label}")
    return text+" | ".join(choices), keys, old


def messages(game, i):
    cue = briefing(game, i)
    if cue:
        return [dict(role="system", content=game["features"]["duel_forecast"]["system"]),
                dict(role="user", content=cue[0])]
