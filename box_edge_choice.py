"""Describe a shot lane that is opening or closing before a carrier reaches the penalty area."""
from math import dist

from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import direction, lane_gap, xy

SCALE = 54.4


def near_edge(s):
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return False
    x,y=xy(s["ball"])
    return .46<=x<1-16.5/SCALE and abs(y)*SCALE<20


def geometry(s):
    me=xy(s["ours"][s["active"]])
    vx,vy=xy(s["ours_direction"][s["active"]])
    rivals=[(xy(p),xy(v)) for j,(p,v,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if j and on]
    now=[p for p,v in rivals]
    if not now:
        return None
    # Measure both sides of the goal, holding the same target for the current and future comparison.
    later=[(x+4*u,y+4*v) for (x,y),(u,v) in rivals]
    projected=(me[0]+4*vx,me[1]+4*vy)
    goal=max(((1,-.052),(1,.052)),key=lambda p:lane_gap(me,p,now))
    current=min(12,lane_gap(me,goal,now)*SCALE)
    future=min(12,lane_gap(projected,goal,later)*SCALE)
    lane=min(12,lane_gap(me,(me[0]+.10,me[1]*.90),now)*SCALE)
    room=min(dist(me,p)*SCALE for p in now)
    return current,future,lane,room,now


def outlet(rows,i,opponents):
    s=rows[i]["state"]
    key=held_key(s)
    if not key:
        return False
    pitch=receivers(s,rows[i-1]["state"] if i else None)
    n,x,y=receiver_on_heading(*pitch,key,.16)
    return bool(n and x>.65 and x>pitch[0]+.06 and abs(y)*SCALE<18 and
                margin(s,n)<-.5 and lane_gap(pitch[:2],(x,y),opponents)*SCALE>=2 and
                min(dist((x,y),p)*SCALE for p in opponents)>=3)


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    s=rows[i]["state"]
    if not near_edge(s):
        return None
    # A pending kick already has an aim and power. Reconsider the route before starting the kick.
    if any(r.get("reply") in ("p","s","l","h") and r["state"]["active"]==s["active"] and
           r["state"]["possession"]==s["possession"] for r in rows[max(0,i-6):i]):
        return None
    g=geometry(s)
    if g is None:
        return None
    now,future,lane,room,rivals=g
    fs=game["features"].copy()
    cfg=fs.pop("box_edge_choice")
    if cfg["mode"]=="early":
        if now<2.5 or (now-future<1.0 and room>4.5):
            return None
    elif now>2.25 or room<2:
        return None
    ordinary=messages_at(dict(game,features=fs),i)[1]["content"]
    if "preference is " not in ordinary:
        return None
    usual=ordinary.split("preference is ",1)[1][0]
    carry=direction((.96,0),xy(s["ours"][s["active"]]))
    if cfg["mode"]=="early":
        if usual not in ("1","2","3","4","6","7","8","9","p","l","h","5","r"):
            return None
        from player_context import KEY_TO_ACTION
        options={"s":"shoot through the open lane now",usual:KEY_TO_ACTION[usual].replace("_"," ")+" to continue the attack"}
        note="Part of their goal is open. The shot lane is narrowing." if now-future>=1 else "Part of their goal is open. A defender is within tackling range soon."
    else:
        if usual!="s":
            return None
        options={"s":"shoot from here"}
        if lane>2 and carry!="5":
            options[carry]="take a touch toward the box"
        if outlet(rows,i,rivals):
            options["p"]="play the short pass to an open onside runner ahead"
        if len(options)==1:
            return None
        note="An outfield defender covers the shooting lane."
    cue="You have the ball just outside their box. "+note+" "+" | ".join(f"{k}={options[k]}" for k in sorted(options))
    return cue,usual,tuple(options)


def messages(game,i):
    data=briefing(game,i)
    if data:
        return [dict(role="system",content=game["features"]["box_edge_choice"]["system"]),dict(role="user",content=data[0])]
