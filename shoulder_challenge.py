"""Offer a standing challenge when the controlled defender is running alongside the dribbler."""
from math import dist,hypot

from player_context import KEY_TO_ACTION
from tactical_context import KEYS,direction,xy

GUIDE=("Our goal is left. @ is the defender you control. When running shoulder to shoulder with a dribbler, "
       "you can keep the line, turn into the path of the next touch, or briefly use standing pressure. "
       "Choose the displayed button that gives you a chance to win the ball without leaving the inside route open.")


def alongside(s):
    side,carrier=s["possession"]
    n=s["active"]
    if side!=1 or not carrier or not n or s["mode"]!="normal" or s["ball"][2]>1:
        return None
    bx,by=xy(s["ball"])
    if not 5<(1+bx)*54.4<37 or abs(by)*54.4>21:
        return None
    vx,vy=xy(s["theirs_direction"][carrier])
    ux,uy=xy(s["ours_direction"][n])
    speed=hypot(vx,vy)
    ours=hypot(ux,uy)
    if vx*54.4>-.17 or speed*54.4<.32 or ours*54.4<.28 or (ux*vx+uy*vy)/(speed*ours)<.72:
        return None
    runner=xy(s["theirs"][carrier])
    me=xy(s["ours"][n])
    rx,ry=(me[0]-runner[0])*54.4,(me[1]-runner[1])*54.4
    along=(rx*vx+ry*vy)/speed
    across=abs(rx*vy-ry*vx)/speed
    if not -3.2<along<1.4 or not .5<across<3.6:
        return None
    nearby=min(dist(xy(p),(bx,by)) for shirt,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if shirt and on)
    if (dist(me,(bx,by))-nearby)*54.4>1.5:
        return None
    # Project past the near shoulder, allowing the defender two ticks of turning inertia.
    step=direction((bx+4*vx,by+4*vy),(me[0]+2*ux,me[1]+2*uy))
    return step,across


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    s=rows[i]["state"]
    cfg=game["features"]["shoulder_challenge"]
    if "pressure" in s["sticky"]:
        pressed=next((j for j in range(i-1,max(-1,i-5),-1) if rows[j].get("reply")=="c"),None)
        # End the short press at 0.3 s, or immediately when the matchup changes.
        if (pressed is None or i-pressed>=3 or rows[pressed]["state"]["possession"]!=s["possession"]
                or rows[pressed]["state"]["active"]!=s["active"] or s["mode"]!="normal"):
            return "The standing challenge has ended. C=release pressure",("C",),"end"
        return "Pressure is held during this close duel. 5=maintain the challenge | C=release pressure",("5","C"),"hold"
    facts=alongside(s)
    if facts is None:
        return None
    # One short intervention per meeting, including when the same pair run together for several seconds.
    start=i
    for j in range(i-1,max(-1,i-13),-1):
        prev=rows[j]["state"]
        if prev["possession"]!=s["possession"] or prev["active"]!=s["active"] or prev["mode"]!="normal":
            break
        if alongside(prev) is not None:
            start=j
    if i-start>=(1 if cfg["mode"]=="press" else 4):
        return None
    fs=game["features"].copy()
    del fs["shoulder_challenge"]
    prompt=messages_at(dict(game,features=fs),i)[-1]["content"]
    if "preference is " not in prompt:
        return None
    usual=prompt.split("preference is ")[1][0]
    step,width=facts
    key="c" if cfg["mode"]=="press" else step
    if key==usual or (key=="5" and cfg["mode"]!="press") or usual not in (*KEYS,"r","5"):
        return None
    option="apply standing pressure now" if key=="c" else f"move {KEY_TO_ACTION[key].replace('_',' ')} across the next touch"
    text=(f"@ is {round(width)} m to the side of their dribbler, running in the same direction toward our box. "
          f"{usual}={KEY_TO_ACTION[usual].replace('_',' ')} | {key}={option}")
    return text,(usual,key),"challenge"


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["shoulder_challenge"]["system"]),dict(role="user",content=cue[0])]
