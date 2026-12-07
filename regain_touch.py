"""Show the backward momentum, tackler and open side on the first touch of a regain."""
from math import dist, hypot

from concession_risk import messages as ranked_messages
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import KEYS, xy
from turnover_steps import VECTORS

GUIDE = ("You control @. You just won the ball while running toward our goal on the left. Sprint and "
         "the previous heading stay held. Releasing sprint slows the next touch. If there is space on "
         "one side, take the ball away from the nearest tackler. A pass uses the current heading. "
         "Choose one displayed button.")


def regain(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>.10 or
            s["ours_direction"][n][0]*54.4>=-.08):
        return None
    for j in range(i-1,max(-1,i-41),-1):
        old=rows[j]["state"]
        if old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"][0]==0:
            return None
        if old["possession"][0]==1:
            break
    else:
        return None
    me=xy(s["ours"][n])
    rivals=[(xy(p),xy(v)) for k,(p,v,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if k and on]
    pressure=min(dist(me,p)*54.4 for p,v in rivals)
    if pressure>=4:
        return None
    # Evaluate only sideways or upfield exits. Opponents retain their measured momentum for three ticks.
    future=[(ox+3*vx,oy+3*vy) for (ox,oy),(vx,vy) in rivals]
    choices=[]
    for k in ("8","9","6","3","2"):
        dx,dy=VECTORS[k]
        target=me[0]+dx*.065,me[1]+dy*.065
        if abs(target[1])*54.4>33.2:
            continue
        space=min(dist(target,p)*54.4 for p in future)
        choices.append((space+.45*dx,k,space))
    if not choices:
        return None
    _,escape,space=max(choices)
    return dict(escape=escape,space=space,pressure=pressure,held=held_key(s))


def briefing(game,i):
    rows=game["decisions"]
    info=regain(rows,i)
    if info is None:
        return None
    s=rows[i]["state"]
    base=ranked_messages(game,i)[1]["content"].split("preference is ")[1][0]
    mode=game["features"]["regain_touch"]["mode"]
    labels={base:KEY_TO_ACTION[base].replace("_"," ")}
    if mode=="ease" and "sprint" in s["sticky"] and base!="R":
        labels["R"]="ease off sprint for the first touch"
    if mode=="escape" and info["escape"]!=base and info["space"]>info["pressure"]+.75:
        key=info["escape"]
        labels[key]="move "+KEY_TO_ACTION[key].replace("_"," ")+" toward the open side"
    if len(labels)<2:
        return None
    head=info["held"]
    facing=("back toward our goal" if head in ("1","4","7") else "upfield" if head in ("3","6","9")
            else "sideways" if head else "released")
    gap="within 2 m" if info["pressure"]<=2 else "2–4 m away"
    cue=f"First touch after winning the ball. @ is moving toward our goal. Movement input is {facing}. A tackler is {gap}. "
    keys=tuple(k for k in ACTION_KEYS if k in labels)
    return cue+" | ".join(f"{k}={labels[k]}" for k in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["regain_touch"]["system"]),dict(role="user",content=cue[0])]
