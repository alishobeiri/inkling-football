"""Offer a runner's interception and cover options using an eight-tick estimate of the ball."""
from math import hypot
from demonstration_context import measurements
from demonstration_scout import scores,weights
from opponent_forecast import SCALE,destination
from passing_targets import held_key
from player_context import ACTION_KEYS,KEY_TO_ACTION
from tactical_context import direction,xy


def messages(game,index):
    s=game["decisions"][index]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"][0]==0 or s["ball"][0]>=-.30:
        return None
    mx,my=xy(s["ours"][n]);bx,by=xy(s["ball"])
    ball_gap=hypot(mx-bx,my-by)*SCALE
    if not 2.5<ball_gap<22:
        return None
    cfg=game["features"]["forecast_defense"]
    if cfg["method"]=="learned":
        tx,ty=destination(s,cfg,8)
    else:
        vx,vy=xy(s["ball_direction"])
        factor=cfg["damping"][int(s["possession"][0]==1)]
        tx=max(-1,min(1,bx+8*vx*factor))
        ty=max(-.65,min(.65,by+8*vy*factor))
    if hypot(tx-bx,ty-by)*SCALE<1.6:
        return None
    ux,uy=xy(s["ours_direction"][n]);origin=(mx+2*ux,my+2*uy)
    meet=direction((tx,ty),origin)
    dx,dy=-1-tx,-ty
    length=max(.001,hypot(dx,dy))
    cover=direction((tx+.09*dx/length,ty+.09*dy/length),origin)
    target_gap=hypot(tx-mx,ty-my)*SCALE
    route=meet if target_gap<=6.5 else cover
    if route=="5":
        return None
    rows=game["decisions"];info=game["features"]["demonstration_scout"]
    rank=scores(measurements(s,rows[max(0,index-4):index]),weights(info["path"],info["sha256"]))
    usual=ACTION_KEYS[int(rank.argmax())]
    proposed="r" if target_gap>4 and held_key(s)==route and "sprint" not in s["sticky"] else route
    if usual==proposed:
        return None
    effect=("accelerate on your held route" if proposed=="r" else
            "move toward the predicted ball" if target_gap<=6.5 else "cover the goal side of the predicted ball")
    opts={proposed:effect,usual:KEY_TO_ACTION[usual].replace("_"," ")}
    relation="goal-side of the ball" if mx<=bx else "recovering from upfield"
    dist="within 3 m" if target_gap<3 else "3-6.5 m" if target_gap<=6.5 else "over 6.5 m"
    who="Their carrier" if s["possession"][0]==1 else "Loose ball"
    bearing=KEY_TO_ACTION[meet].replace("_"," ") if meet!="5" else "at your feet"
    text=(f"{who} in our half. @ is {relation}. In 0.8 s the ball is projected {bearing} from @, {dist} away. "
          + " | ".join(f"{k}={opts[k]}" for k in ACTION_KEYS if k in opts))
    return [{"role":"system","content":cfg["system"]},{"role":"user","content":text}]
