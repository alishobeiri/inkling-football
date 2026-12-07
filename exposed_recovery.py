"""Describe the options at the first outfield touch when at most one teammate is goal-side."""
from math import dist

from passing_targets import held_key
from phase_controls import keys_for, options
from protected_pass import support, turn
from sampling_protocol import displayed_keys
from tactical_context import direction, xy


def first_touch(rows, i):
    s=rows[i]["state"]
    n=s["active"]
    if (not i or not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=0
            or rows[i-1]["state"]["possession"][0]==0):
        return None
    cover=sum(j not in (0,n) and on and p[0]<s["ball"][0]
              for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])))
    if cover>1:
        return None
    me=xy(s["ours"][n])
    gap,rival=min((dist(me,xy(p))*54.4,j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if j and on)
    if gap>3:
        return None
    prior=i-1
    while prior>=0:
        z=rows[prior]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal":
            return None
        if z["possession"][0]>=0:
            if z["possession"][0]==0:
                return None
            break
        prior-=1
    if prior<0:
        return None
    outlet=support(s,rows[i-1]["state"])
    return dict(cover=cover,gap=gap,rival=rival,approach=direction(xy(s["theirs"][rival]),me),
                turn=turn(s),held=held_key(s),outlet=outlet[2] if outlet else None,
                aim=outlet[1] if outlet else None)


def alternatives(s,f):
    return dict(space=f["turn"],wing="9" if s["ours"][s["active"]][1]<0 else "3",loft="h",
                outlet=("p" if f["aim"]==f["held"] else f["aim"]) if f["outlet"] is not None else None)


def field_vector(s,f):
    me=xy(s["ours"][s["active"]])
    rival=xy(s["theirs"][f["rival"]])
    v=xy(s["ours_direction"][s["active"]])
    b=xy(s["ball_direction"])
    side=1 if me[1]>=0 else -1
    return [me[0],abs(me[1]),f["cover"],f["gap"],(rival[0]-me[0])*54.4,(rival[1]-me[1])*side*54.4,
            v[0]*544,v[1]*side*544,b[0]*544,b[1]*side*544,s["ball"][2],"sprint" in s["sticky"],
            f["held"] in ("4","7","1"),f["outlet"] is not None,f["aim"] is not None and f["aim"]==f["held"]]


def messages(game,i):
    from player_context import messages_at
    f=first_touch(game["decisions"],i)
    if not f:
        return None
    fs=game["features"].copy()
    cfg=fs.pop("exposed_recovery")
    learned=None
    if "estimate" in cfg:
        model=cfg["estimate"]
        x=field_vector(game["decisions"][i]["state"],f)
        scaled=[max(-3,min(3,(v-m)/d)) for v,m,d in zip(x,model["mean"],model["scale"],strict=True)]
        actions=alternatives(game["decisions"][i]["state"],f)
        values=[(w[0]+sum(a*b for a,b in zip(w[1:],scaled,strict=True)),label)
                for label,w in model["weights"].items() if actions[label]]
        if not values or max(values)[0]<model["threshold"]:
            return None
        learned=actions[max(values)[1]]
    standard=messages_at(dict(game,features=fs),i)[-1]["content"]
    controls=keys_for(*options(fs))
    choices=set(displayed_keys(standard,controls))
    if f["turn"]:
        choices.add(f["turn"])
    if f["outlet"] and f["aim"]==f["held"]:
        choices.add("p")
    if f["held"] in ("9","6","3"):
        choices.add("h")
    if learned:
        choices.add(learned)
    desc=lambda k:controls[k].replace("_"," ") if k else "none"
    line=("First touch in our half. "+("Zero outfield teammates" if not f["cover"] else "One outfield teammate")
          +" closer to our goal. Challenger "+("within a metre" if f["gap"]<1 else "within three metres")
          +" on your "+desc(f["approach"])+". Held direction "+desc(f["held"])+". ")
    if f["outlet"] is None:
        line+="No clear short outlet detected. "
    elif f["aim"]==f["held"]:
        line+="Current aim leads to an open short outlet. "
    else:
        line+="Open short outlet lies "+desc(f["aim"])+" of you. A kick on current aim can miss that teammate. "
    if f["turn"]:
        line+="Most space for a touch is "+desc(f["turn"])+". "
    if learned:
        line+="Earlier matched positions favor "+desc(learned)+" on this touch. "
    return [dict(role="system",content=cfg["system"]),
            dict(role="user",content=line+" | ".join(f"{k}={desc(k)}" for k in sorted(choices)))]
