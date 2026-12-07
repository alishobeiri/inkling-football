"""Show how releasing a pending pass or pressing for one more tick changes the estimated outlet."""
from math import dist

from onside_passing import margin
from outlet_windup import POWER,windup
from passing_targets import held_key,receiver_on_heading,receivers
from player_context import KEY_TO_ACTION
from tactical_context import lane_gap,xy

EXP={"p":.70,"l":.65,"h":.55}


def target(pitch,key,aim,ticks,offset,scale):
    duration=min(6,max(1,ticks+offset))
    gauge=max(0,min(1,(duration*100-60)/940))
    length=min(60,max(1,60*max(.01,gauge**EXP[key])))*scale/54.4
    return receiver_on_heading(*pitch,aim,length)


def outlet(s,origin,rival_positions,predicted):
    n,x,y=predicted
    room=min(dist((x,y),p)*54.4 for pos in rival_positions for p in pos)
    lane=min(lane_gap(origin,(x,y),pos)*54.4 for pos in rival_positions)
    safe=n!=0 and margin(s,n)<=-.75 and room>=3.2 and lane>=2
    return dict(shirt=n,room=room,lane=lane,safe=safe)


def read(rows,i,params,whole_pitch=False):
    if not i or rows[i-1]["reply"] not in POWER:
        return None
    now=rows[i]["state"]
    n=now["active"]
    aim=held_key(now)
    if not n or not aim or now["mode"]!="normal" or now["possession"]!=[0,n] or (not whole_pitch and now["ball"][0]>=0):
        return None
    key=rows[i-1]["reply"]
    start=i
    while start and rows[start-1]["reply"]==key:
        s=rows[start-1]["state"]
        if (s["score"]!=now["score"] or s["mode"]!="normal" or s["active"]!=n or s["possession"]!=[0,n]
                or held_key(s)!=aim or (not whole_pitch and s["ball"][0]>=0)):
            return None
        start-=1
        if i-start>5:
            return None
    for r in reversed(rows[max(0,start-6):start]):
        if r["state"]["possession"]!=[0,n] or r["state"]["mode"]!="normal":
            break
        if r["reply"] in ("p","h","l","s"):
            return None
    if not windup([r["state"] for r in rows[start:i+1]],n):
        return None
    pitch=receivers(rows[start]["state"],rows[start-1]["state"] if start else None)
    pair=[target(pitch,key,aim,i-start+t,*params) for t in (0,1)]
    if pair[0][0]==pair[1][0]:
        return None
    op=[(xy(p),xy(v)) for p,v,on in zip(now["theirs"],now["theirs_direction"],now["theirs_active"]) if on]
    rivals=[[(x+t*u,y+t*v) for (x,y),(u,v) in op] for t in (0,4)]
    current=receivers(now,rows[i-1]["state"])
    positions={p[0]:p for p in current[2]}
    if not all(p[0] in positions for p in pair):
        return None
    let_go,hold=[outlet(now,current[:2],rivals,positions[p[0]]) for p in pair]
    if let_go["safe"]==hold["safe"]:
        return None
    return dict(start=start,key=key,ticks=i-start,release=let_go,hold=hold)


def messages(game,i):
    cfg=game["features"]["pass_gauge"]
    f=read(game["decisions"],i,cfg["params"],cfg.get("whole_pitch",False))
    if not f:
        return None
    def describe(option):
        who="our goalkeeper" if option["shirt"]==0 else f"our #{option['shirt']}"
        return f"{who} ({option['room']:.0f} m of room, {option['lane']:.0f} m lane clearance)"
    a,b=f["release"],f["hold"]
    k=f["key"]
    best="5" if a["safe"] else k
    half="our half" if game["decisions"][i]["state"]["ball"][0]<0 else "their half"
    prompt=(f"@ has held {KEY_TO_ACTION[k].replace('_',' ')} for {f['ticks']} ticks in {half}. "
            f"Estimated open outlet uses {best}. 5=release the pass button with your aim held, toward {describe(a)}"
            f" | {k}=press one more tick to reach {describe(b)}")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=prompt)]
