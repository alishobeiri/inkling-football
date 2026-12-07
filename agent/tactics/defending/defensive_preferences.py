"""Estimate competing native controls for denying a shot and for winning the ball."""
from math import hypot
import numpy as np

from demonstration_context import measurements
from demonstration_scout import scores, weights
from tactical_context import xy
from player_context import ACTION_KEYS, KEY_TO_ACTION

Q = 2**-.5
DIRECTIONS = np.array([(-1,0),(-Q,-Q),(0,-1),(Q,-Q),(1,0),(Q,Q),(0,1),(-Q,Q)])
assert list(ACTION_KEYS[1:9])==list("47896321")


def unit(x, y):
    length=max(.003,hypot(x,y))
    return np.array([x/length,y/length])


def alternatives(s, f, logits, coeff):
    """Return an action utility estimate and the phase, using only visible pitch measurements."""
    side,owner=s["possession"]
    n=s["active"]
    bx,by=xy(s["ball"])
    if s["mode"]!="normal" or n==0 or bx>-.20 or side==0 and owner!=n:
        return logits,None
    mx,my=xy(s["ours"][n])
    v=logits.copy()
    if side==0:
        if bx>-.42:
            return logits,None
        # A pass or a clearance can change the location of the next duel.
        under=f["nearest defender distance"]<6
        v[ACTION_KEYS.index("h")]+=coeff[5] if under else 0
        v[ACTION_KEYS.index("l")]+=coeff[6] if under else 0
        v[ACTION_KEYS.index("p")]+=coeff[7] if f["receiver lane clearance"]>3 else 0
        return v,"our regain"
    vx,vy=xy(s["theirs_direction"][owner] if side==1 else s["ball_direction"])
    ux,uy=xy(s["ours_direction"][n])
    gap=hypot(bx-mx,by-my)
    dt=min(12,max(2,gap/.015))
    tx=max(-.99,min(.99,bx+vx*dt))
    ty=max(-.62,min(.62,by+vy*dt))
    meet=unit(tx-mx-ux*2,ty-my-uy*2)
    # Stand goal-side of the projected carrier, between the ball and the far post.
    _,ky=xy(s["ours"][0])
    post=.065 if ky<=0 else -.065
    fx,fy=unit(-1-tx,post-ty)
    depth=min(.17,max(.045,gap*.65))
    cover=unit(tx+fx*depth-mx-ux*2,ty+fy*depth-my-uy*2)
    v[1:9] += coeff[0]*(DIRECTIONS@meet) + coeff[1]*(DIRECTIONS@cover)
    v[1:9] += coeff[2]*(DIRECTIONS@unit(ux,uy)) if gap<.12 else 0
    v[ACTION_KEYS.index("r")]+=coeff[3] if gap>.075 and "sprint" not in s["sticky"] else 0
    v[ACTION_KEYS.index("t")]+=coeff[4] if side==1 and gap<.08 else 0
    return v,"their carrier" if side==1 else "the loose ball"


def messages(game,index):
    from demonstration_scout import messages as original
    cfg=game["features"]["defensive_preferences"]
    rows=game["decisions"]
    s=rows[index]["state"]
    if s["mode"]!="normal" or s["active"]==0 or s["ball"][0]>-.20:
        return original(game,index)
    scout=game["features"]["demonstration_scout"]
    f=measurements(s,rows[max(0,index-4):index])
    original_logits=scores(f,weights(scout["path"],scout["sha256"]))
    revised,phase=alternatives(s,f,original_logits,cfg["coefficients"])
    press=int(np.argmax(original_logits))
    protect=int(np.argmax(revised))
    if phase is None or press==protect:
        return original(game,index)
    menu=" | ".join(f"{k}={KEY_TO_ACTION[k].replace('_',' ')}" for k in [ACTION_KEYS[i] for i in sorted((press,protect))])
    location="central" if abs(s["ball"][1])<.13 else "towards the wing"
    gap="next to @" if f["distance from @ to ball"]<4 else "beyond immediate tackling range"
    status="ahead" if s["score"][0]>s["score"][1] else "behind" if s["score"][0]<s["score"][1] else "level"
    text=(f"Score {status}. In our half, {phase}, {location}. Ball {gap}. "
          f"@ is {'goal-side of the ball' if f['ball ahead of @']>=0 else 'chasing back'}. "
          f"Actions in fixed control order: {menu}.")
    return [{"role":"system","content":cfg["system"]},{"role":"user","content":text}]
