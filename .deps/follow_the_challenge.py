"""Let the hosted player reassess its chosen pre-contact run at each of the next three ticks."""
from math import dist

from outlet_pass_intent import pair
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


SYSTEM = ("You control @ and defend the left goal. You started a run to meet a contested ball on the "
          "goal side. Read the ball again. Continue that run if you can reach it and protect the goal. "
          "Change course if the ball, the opponent or your momentum has moved the contest." + BALANCED_SUFFIX)


def reconsider(game,i,key,choose):
    start = game.get("challenge_run")
    if not start:
        return key
    s = game["decisions"][i]["state"]
    n = s["active"]
    side,shirt = s["possession"]
    ball = metres(s["ball"])
    if (i-start["tick"]>3 or s["mode"]!="normal" or s["score"]!=[0,0] or
            n!=start["shirt"] or side==0 or (side==1 and start["rival"]>=0 and shirt!=start["rival"])
            or key not in UNIT or dist(metres(s["ours"][n]),ball)>6):
        game.pop("challenge_run")
        return key
    old=start["heading"]
    if old==key:
        return key
    carrier="The ball is loose" if side<0 else f"Their #{shirt} controls the ball"
    velocity=metres(s["ball_direction"] if side<0 else s["theirs_direction"][shirt])
    runner=metres(s["ours"][n])
    movement=metres(s["ours_direction"][n])
    future=tuple(p+2*v for p,v in zip(ball,velocity))
    def label(k):
        loc=tuple(p+1.2*v+.7*u for p,v,u in zip(runner,movement,UNIT[k]))
        return (f"{k}=run {KEY_TO_ACTION[k].replace('_',' ')}. In 0.2 s estimated {dist(loc,future):.1f} m "
                f"from the ball and {54.4+loc[0]:.1f} m from our goal line")
    text=(f"@ #{n} started moving {KEY_TO_ACTION[old].replace('_',' ')} {(i-start['tick'])/10:.1f} s ago. "
          f"{carrier}, {dist(ball,runner):.1f} m away and {54.4+ball[0]:.1f} m from our goal line. "
          +label(key)+" | "+label(old))
    picked=choose(pair(SYSTEM,text))
    if picked not in (key,old):
        raise ValueError("Unexpected follow-up direction")
    if picked!=old:
        game.pop("challenge_run")
    return picked
