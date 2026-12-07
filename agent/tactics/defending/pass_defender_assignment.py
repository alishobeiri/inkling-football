"""Allocate the first defender while a released opposition pass is still travelling."""
from math import dist,hypot
from opponent_receiver import weights
from defensive_switch import SWITCH_RULES
from running_ball import ball_at,encode,predictions
from sampling_protocol import MENU_SUFFIX
from tactical_context import direction, xy

M=54.4
SYSTEM=("You control one defender, @. We defend the left goal. As a pass travels, read which opponent "
        "is likely to receive and which defender can reach the goal-side shoulder first. The switch "
        "button asks the game to choose another defender. Check who you actually control. "
        "Choose one displayed button."+MENU_SUFFIX)
SWITCH_SYSTEM=SYSTEM.removesuffix(MENU_SUFFIX)+" "+SWITCH_RULES+MENU_SUFFIX

def released(rows,i):
    if i<=0:return None
    s=rows[i]["state"];p=rows[i-1]["state"];side,n=p["possession"]
    if (s["possession"][0]!=-1 or side!=1 or not n or s["mode"]!="normal"
        or p["mode"]!="normal" or p["score"]!=s["score"] or s["ball"][0]>.15):return None
    v=xy(s["ball_direction"]);last=xy(p["ball_direction"])
    if hypot(*v)*M<.65 or dist(v,last)*M<.36:return None
    return n

def read(rows,i,model):
    kicker=released(rows,i)
    if kicker is None:return None
    s=rows[i]["state"];n=s["active"]
    if n==0:return None
    x,mask=encode(s,0,kicker)
    p,t=predictions(x,mask,weights(model["path"],model["sha256"]))
    number=int(p.argmax())
    if not 11<number<22 or number==11+kicker or p[number]<model["confidence"]:return None
    eta=float(t[number])
    if eta<4:return None
    dest=ball_at(s,eta)
    if not -.99<dest[0]<-.23 or abs(dest[1])*M>24:return None
    depth=hypot(1+dest[0],dest[1])
    target=(dest[0]-.064*(1+dest[0])/max(.02,depth),dest[1]-.064*dest[1]/max(.02,depth))
    def arrival(j):
        q=xy(s["ours"][j]);v=xy(s["ours_direction"][j])
        position=(q[0]+min(4,eta)*v[0],q[1]+min(4,eta)*v[1])
        return dist(position,target)*M
    nearest=min((j for j,on in enumerate(s["ours_active"]) if j and on),key=arrival)
    d0,d1=arrival(n),arrival(nearest)
    if d1>min(19,5.5+.83*eta):return None
    return dict(receiver=number-11,shirt=nearest,start_shirt=n,eta=eta,confidence=float(p[number]),
                target=target,dest=dest,our_gap=d0,best_gap=d1,switch=nearest!=n and d0>=d1+3.3)

def decision(rows,i,cfg):
    s=rows[i]["state"];n=s["active"];side,owner=s["possession"]
    if n==0 or s["mode"]!="normal" or side==0:return None
    start=i
    if side==1:
        # Allow a few steps to protect the goal side after their new receiver controls it.
        while start and rows[start]["state"]["possession"]==[1,owner] and i-start<=4:start-=1
        if i-start>4 or rows[start]["state"]["possession"][0]!=-1:return None
    while start and rows[start-1]["state"]["possession"][0]==-1 and i-start<25:
        if rows[start-1]["state"]["mode"]!="normal" or rows[start-1]["state"]["score"]!=s["score"]:return None
        start-=1
    if cfg["mode"]=="switch_only" and start!=i:return None
    info=read(rows,start,cfg["forecast"])
    if not info:return None
    condition=cfg.get("condition","always")
    if condition=="early" and info["eta"]<10:return None
    if condition not in ("always","early"):raise ValueError(condition)
    current=cfg["mode"] in ("track_inside","cut_pass","meet_runner")
    if current:
        if info["switch"] or info["start_shirt"]!=info["shirt"] or n!=info["shirt"]:return None
    elif not info["switch"]:return None
    if side==1 and owner!=info["receiver"]:return None
    who=info["receiver"]
    if cfg["mode"] in ("screen_second","mark_second"):
        from second_runner_cover import select,move
        if i-start>min(26,info["eta"]+5) or n!=info["start_shirt"]:return None
        kicker=rows[start-1]["state"]["possession"][1]
        extra=select(rows[start]["state"],info,kicker)
        if extra is None:return None
        return move(s,info,kicker,cfg["mode"],extra)
    if i==start and cfg["mode"] in ("switch_only","switch_cover"):
        if any(r.get("reply")=="w" for r in rows[max(0,i-6):i]):return None
        return (f"The pass is travelling toward their #{who}. A teammate is closer to the inside shoulder. "
                "w=ask to switch to a defender near the receiver | 5=stay with the current defender",("w","5"))
    if cfg["mode"]=="switch_cover" and rows[start].get("reply")!="w":return None
    if not current and cfg["mode"] not in ("switch_cover","cover_only"):return None
    if i-start>min(26,info["eta"]+5):return None
    dest=info["dest"]
    if side==1:
        q=xy(s["theirs"][owner]);v=xy(s["theirs_direction"][owner])
        dest=(q[0]+2*v[0],q[1]+2*v[1])
    length=max(.02,hypot(1+dest[0],dest[1]))
    position=xy(s["ours"][n]);v=xy(s["ours_direction"][n])
    projected=(position[0]+2*v[0],position[1]+2*v[1])
    target=(dest[0]-.064*(1+dest[0])/length,dest[1]-.064*dest[1]/length)
    intent="cover the inside route to goal"
    if cfg["mode"]=="meet_runner":
        target=dest
        intent="meet the receiver at the first touch"
    if cfg["mode"]=="cut_pass" and side==-1:
        height=s["ball"][2];up=s["ball_direction"][2]
        for t in range(1,min(18,max(2,int(info["eta"]-(i-start))+1))):
            if height+t*up-.049*t*t>1.8:continue
            point=ball_at(s,t)
            if dist(projected,point)*M>1.1+.72*max(0,t-2):continue
            target=point
            intent="step across the ball before the receiver"
            break
    if dist(projected,target)*M>22:return None
    move="x" if dist(projected,target)*M<.85 else direction(target,projected)
    if move=="5":return None
    text=(f"You control #{n}. Their #{who} has the ball." if side==1 else f"You control #{n}. The pass is on its way to their likely receiver #{who}.")
    return text+f" {move}={intent} | 5=continue on your current heading",(move,"5")

def briefing(game,i):
    cfg=game["features"]["pass_defender_assignment"]
    cue=decision(game["decisions"],i,cfg)
    if cue:return cue[0],"5",cue[1]

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["pass_defender_assignment"]["system"]),dict(role="user",content=cue[0])]
