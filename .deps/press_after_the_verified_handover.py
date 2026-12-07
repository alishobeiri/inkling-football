"""Give the newly selected defender a first choice and let Inkling release a press as play evolves."""
from math import dist

from grade_first_input_after_trailing_handoff import GUIDE,menu
from hand_off_the_runner_from_the_wrong_side import reconsider as switch
from outlet_pass_intent import pair
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import metres


REVIEW=("You control @ and are pressing after changing defenders. Decide whether to keep chasing or release "
        "pressure to protect the space behind you. Read who has the ball and where the other defender is. "
        +PRESSURE_RULES+BALANCED_SUFFIX)


def reconsider(game,t,usual,choose):
    rows=game["decisions"]
    s=rows[t]["state"]
    handover= switch(game,t,usual,choose)
    if handover!=usual:
        return handover
    history=game.get("trailing_handoffs",[])
    last=history[-1] if history else None
    if (last and t==last["tick"]+1 and last["key"]=="w" and last["original"]!="w"
        and rows[t-1]["reply"]=="w" and s["active"] not in (0,last["previous"]) and s["mode"]=="normal"
        and s["score"]==rows[t-1]["state"]["score"] and s["possession"][0]==1
        and s["possession"]==rows[t-1]["state"]["possession"]):
        options,text=menu(s,last["previous"],usual)
        key=choose(pair(GUIDE,text)) if len(options)>1 else usual
        if key not in options:
            raise ValueError("Unlisted first button for the new defender")
        game.setdefault("post_switch_actions",[]).append(dict(stage="first",tick=t,original=usual,choice=key,
            previous=last["previous"],active=s["active"],carrier=s["possession"][1]))
        if key=="c":
            game["post_switch_press"]=dict(start=t,review=t+4,carrier=s["possession"],active=s["active"],old=last["previous"])
        return key
    press=game.get("post_switch_press")
    if not press:
        return usual
    if "pressure" not in s["sticky"]:
        del game["post_switch_press"]
        return usual
    if t<press["review"] and s["possession"]==press["carrier"] and s["active"]==press["active"] and s["mode"]=="normal":
        return usual
    n=s["active"]
    side,shirt=s["possession"]
    pitch=metres(s["ball"])
    gap=dist(metres(s["ours"][n]),pitch)
    other=dist(metres(s["ours"][press["old"]]),pitch)
    owner=f'Our #{shirt} controls it' if side==0 else f'Their #{shirt} controls it' if side==1 else "It is loose"
    action=keys_for(True,True,True)[usual].replace("_"," ")
    text=(f'@ #{n} is {gap:.1f} m from the ball, the previous defender #{press["old"]} is {other:.1f} m away. '
          f'{owner}. Play is {s["mode"]}. Pressure has been held {(t-press["start"])/10:.1f} s. '
          f'C=release pressure | {usual}=continue {action} with pressure held')
    key=choose(pair(REVIEW,text))
    if key not in ("C",usual):
        raise ValueError("Unlisted pressure review")
    game["post_switch_actions"].append(dict(stage="review",tick=t,choice=key,original=usual,active=n))
    if key=="C":
        del game["post_switch_press"]
    else:
        press.update(review=t+4,carrier=s["possession"],active=n)
    return key
