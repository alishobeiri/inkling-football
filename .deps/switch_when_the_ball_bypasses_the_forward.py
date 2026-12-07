"""Show the controlled forward how far a defensive transition has already moved past him."""
from math import dist

from defensive_switch import SWITCH_RULES
from outlet_pass_intent import pair
from phase_controls import keys_for
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


GUIDE = ("You defend the left goal. You control @. The ball has passed @ on its way toward our goal. "
         "Compare the distances before deciding whether to switch. Your teammates keep moving. You can also "
         "keep control while the nearer teammate defends. "+SWITCH_RULES+" Choose one listed button."+BALANCED_SUFFIX)


def distances(s):
    side,runner=s["possession"]
    n=s["active"]
    if s["mode"]!="normal" or s["score"][1] or side==0 or n<1:
        return
    ball=metres(s["ball"])
    me=metres(s["ours"][n])
    gap=dist(me,ball)
    if ball[0]>0 or me[0]-ball[0]<12 or gap<18 or (side<0 and metres(s["ball_direction"])[0]>-.15):
        return
    others=[(dist(metres(p),ball),j) for j,p in enumerate(s["ours"]) if j and j!=n and s["ours_active"][j]]
    if not others:
        return
    near,shirt=min(others)
    if near>12 or gap-near<14:
        return
    return dict(active=n,owner=runner if side==1 else None,gap=gap,near=near,shirt=shirt,ball_x=ball[0])


def opening(memory,t,s,usual):
    a=distances(s)
    if not a:
        memory["count"]=0
        return
    # An automatic change of shirt starts a new observation period.
    consecutive=memory.get("active")==s["active"] and memory.get("last")==t-1
    count=memory.get("count",0)+1 if consecutive else 1
    memory.update(count=count,active=s["active"],last=t)
    if count!=4 or t<memory.get("next",0):
        return
    memory["next"]=t+60
    text=None
    if usual in (*UNIT,"5","r","R","x"):
        choices=[f'{usual}=keep @ and use '+keys_for(True,True,True)[usual].replace("_"," "),
                 'w=request a switch to defend the ball']
        if (t+s["active"])%2:
            choices.reverse()
        who=f'Their #{a["owner"]} has the ball' if a["owner"] is not None else "The ball is loose and traveling toward our goal"
        text=(f'{who}, {abs(a["ball_x"]):.1f} m inside our half. You still control @ #{a["active"]}, '
              f'{a["gap"]:.1f} m from the ball. Our nearest other outfielder #{a["shirt"]} is '
              f'{a["near"]:.1f} m from it. @ has remained upfield for four consecutive observations. '
              +" | ".join(choices))
    return dict(**a,menu=text)


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    cue=opening(game.setdefault("bypassed_memory",{}),t,game["decisions"][t]["state"],key)
    if not cue or not cue["menu"]:
        return key
    pick=choose(pair(GUIDE,cue["menu"]))
    if pick not in (key,"w"):
        raise ValueError("Unlisted switch on transition")
    game.setdefault("bypassed_choices",[]).append(dict(tick=t,original=key,key=pick,active=cue["active"],
        nearest=cue["shirt"],active_gap=cue["gap"],nearest_gap=cue["near"]))
    return pick
