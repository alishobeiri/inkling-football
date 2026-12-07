"""Estimate whether an own-half restart can safely bypass the first opponent with a driven pass."""
from collections import Counter
from functools import lru_cache

from choose_the_ground_restart import opening
from hard_evals import read
from home_free_kick import estimates,option,taker
from outlet_pass_intent import pair
from pass_delivery_value import BUTTONS
from probe_own_half_free_kicks import OUT as PREVIOUS
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX


SYSTEM=("You attack right. Take our free kick in our half. Protect us against a counterattack and look for "
        "a pass we can move forward from. Compare the three delivery types using outcomes from earlier "
        "football matches. A driven pass can bypass the closest marker. A loft can reach a free runner beyond "
        "the press. The receiver will depend on the subsequent aim. The numbers label plans on this play. "
        "Choose one listed number."+BALANCED_SUFFIX)
CONFIG=PREVIOUS/"values.json"
PLANS={"h":"loft the ball", "l":"drive a long pass", "p":"play a short ground pass"}


@lru_cache(maxsize=1)
def model():
    return read(CONFIG)


def proposal(rows,t,original,cfg):
    base=opening(rows,t,original)
    if not base:
        return
    s=rows[t]["state"]
    q=estimates(s,taker(rows,t),cfg)
    if option(original,q,cfg["margin"])!="l":
        return
    facts=base["menu"].split("h=",1)[0]
    intro=(f'{facts}Score {s["score"][0]}–{s["score"][1]}. Estimated eight-second outcomes from similar '
           'restarts, including opponent control in our half before play stops. ')
    descriptions={}
    for k,v in zip(BUTTONS,q,strict=True):
        descriptions[k]=(f'{PLANS[k]}, secure control {v[0]:.0%}, advance 8 m under control {v[1]:.0%}, '
                         f'lose the ball in our half {v[2]:.0%}')
    return dict(intro=intro,plans=descriptions,forward=base["forward"],outlet=base["outlet"])


def pick_plan(cue,choose):
    keys=tuple(PLANS)
    picks=[]
    for offset in range(3):
        mapping={str(i+1):keys[(i+offset)%3] for i in range(3)}
        menu=cue["intro"]+" | ".join(f'{n}={cue["plans"][k]}' for n,k in mapping.items())
        answer=choose(pair(SYSTEM,menu))
        picks.append(mapping[answer])
    key,n=Counter(picks).most_common(1)[0]
    return (key if n>=2 else "h"),picks


def reconsider(game,t,usual,choose):
    original=speed(game,t,usual,choose)
    if original!="h":
        return original
    cue=proposal(game["decisions"],t,original,model())
    if not cue:
        return original
    picked,votes=pick_plan(cue,choose)
    game.setdefault("driven_restart_choices",[]).append(dict(tick=t,original=original,key=picked,votes=votes,
          forward=cue["forward"],outlet=cue["outlet"]))
    return picked
