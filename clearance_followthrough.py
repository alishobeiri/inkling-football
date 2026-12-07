"""Show the defender's held direction, the reachable short outlet, and the last kick."""
from math import hypot

from demonstration_context import measurements
from demonstration_scout import scores, weights
from passing_targets import held_key, receiver_on_heading, receivers
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import lane_gap, xy


def messages(game, index):
    rows=game["decisions"]
    s=rows[index]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=-.42:
        return None
    start=index
    while start and index-start<7:
        prev=rows[start-1]["state"]
        if prev["possession"]!=[0,n] or prev["mode"]!="normal" or prev["active"]!=n:
            break
        start-=1
    if rows[index]["frame"]-rows[start]["frame"]>=7:
        return None
    wide="9" if s["ball"][1]<0 else "3"
    heading=held_key(s)
    opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    mx,my,targets=receivers(s,rows[index-1]["state"] if index else None)
    near=min(hypot(x-mx,y-my) for x,y in opponents)
    if s["ball"][0]<=-.733 and near>.13:
        return None
    cfg=game["features"]["demonstration_scout"]
    f=measurements(s,rows[max(0,index-4):index])
    ranked=scores(f,weights(cfg["path"],cfg["sha256"]))
    usual=ACTION_KEYS[int(ranked.argmax())]
    choices={usual:KEY_TO_ACTION[usual].replace("_"," ")}
    outlet=False
    if heading:
        i,x,y=receiver_on_heading(mx,my,targets,heading,.16)
        outlet=(i!=0 and x>=mx-.03 and .065<hypot(x-mx,y-my)<.39 and
                min(hypot(x-ox,y-oy) for ox,oy in opponents)>.08 and lane_gap((mx,my),(x,y),opponents)>.045)
    if outlet:
        choices["p"]="short pass to the open teammate along your held direction"
    if heading==wide:
        choices["h"]="loft up the wing you already face"
    else:
        choices[wide]="turn diagonally upfield toward the near wing"
    if len(choices)==1:
        other=ACTION_KEYS[int(ranked.argsort()[-2])]
        choices[other]=KEY_TO_ACTION[other].replace("_"," ")
    previous=rows[index-1].get("reply") if index>start else None
    last=(" You just pressed "+KEY_TO_ACTION[previous].replace("_"," ")+" and still have the ball."
          if previous in ("l","p","h","s") else "")
    pressure="within tackling distance" if near<.074 else "more than four metres away"
    bearing=KEY_TO_ACTION[heading].replace("_"," ") if heading else "none"
    lane="A short outlet is open" if outlet else "No clear short outlet along the current heading"
    prompt=(f"@ has the ball in our defensive third. Closest opponent {pressure}. Held movement {bearing}. "
            f"{lane}.{last} "+" | ".join(f"{k}={choices[k]}" for k in ACTION_KEYS if k in choices))
    return [{"role":"system","content":game["features"]["clearance_followthrough"]["system"]},
            {"role":"user","content":prompt}]
