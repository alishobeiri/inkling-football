"""Check where nearby opponents can step into a prospective ground-pass route."""
from math import dist
from tactical_context import lane_gap, xy

def open_ground_lane(s,shirt,button):
    if button=="h":
        return True
    ball=xy(s["ball"])
    target=xy(s["ours"][shirt])
    rivals=[xy(q) for q,on in zip(s["theirs"],s["theirs_active"]) if on]
    if lane_gap(ball,target,rivals)*54.4<2:return False
    carrier=xy(s["ours_direction"][s["active"]]);run=xy(s["ours_direction"][shirt])
    start=tuple(x+3*v for x,v in zip(ball,carrier))
    end=tuple(x+3*v for x,v in zip(target,run))
    projected=[]
    for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]):
        if on:projected.append(tuple(x+3*u for x,u in zip(xy(p),xy(v))))
    return min(dist(end,q) for q in projected)*54.4>=3 and lane_gap(start,end,projected)*54.4>=2

def read(rows,i,proposed):
    from kick_release_aim import cue, snapshot, forward_support
    f=snapshot(rows,i,proposed)
    if not f:return None
    s=rows[i]["state"]
    if not forward_support(s,f["mate"]) or not open_ground_lane(s,f["mate"],f["key"]):
        return None
    return cue(rows,i,proposed,"forward_support")

def decide(game,i,choose):
    from pass_review import decide as first_choice
    proposed=first_choice(game,i,choose)
    result=read(game["decisions"],i,proposed)
    if result:
        game["decisions"][i]["release_reply"]=proposed
        return choose([dict(role="system",content=game["features"]["release_lane_safety"]["system"]),
                       dict(role="user",content=result[0])])
    return proposed

def briefing(game,i):
    proposed=game["decisions"][i].get("release_reply")
    if proposed:return read(game["decisions"],i,proposed)

def messages(game,i):
    result=briefing(game,i)
    if result:return [dict(role="system",content=game["features"]["release_lane_safety"]["system"]),dict(role="user",content=result[0])]
