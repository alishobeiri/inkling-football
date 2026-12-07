"""Read a third player's passing lane as a teammate's pass reaches the controlled player."""
from math import dist

from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import KEYS, direction, lane_gap, xy
from turnover_steps import VECTORS

GUIDE=("You control @. On receiving a pass under pressure in our own half, look for a third teammate with room. "
       "A first touch away from the challenger can give you time to pass. Check the lane and offside line "
       "before playing the ball. The direction stays held while you aim. Choose one displayed button.")


def reception(rows, i):
    if not i:
        return None
    s = rows[i]["state"]
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["possession"] != [0,n] or
            rows[i-1]["state"]["possession"] == s["possession"] or s["ball"][0] > .45):
        return None
    for t in range(i-1,max(-1,i-42),-1):
        z = rows[t]["state"]
        if z["score"] != s["score"] or z["mode"] != "normal" or z["possession"][0] == 1:
            return None
        if z["possession"][0] == 0:
            passer = z["possession"][1]
            if passer == n:
                return None
            for j in range(t,max(-1,t-9),-1):
                r = rows[j]
                if r["state"]["mode"] != "normal" or r["state"]["possession"] != [0,passer]:
                    break
                if r["state"]["active"] == passer and r.get("reply") in ("p","h","l"):
                    return passer
            return None
    return None


def read(rows, i):
    passer = reception(rows,i)
    if passer is None:
        return None
    s = rows[i]["state"]
    n = s["active"]
    me = xy(s["ours"][n])
    rivals = [(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    defender,_ = min(rivals, key=lambda e:dist(e[0],me))
    gap = dist(me,defender)*54.4
    if gap>6.0:
        return None
    mx,my,targets = receivers(s,rows[i-1]["state"])
    predicted = [(p[0]+3*v[0],p[1]+3*v[1]) for p,v in rivals]
    current = [p for p,_ in rivals]
    head = held_key(s)
    choices = []
    for k in KEYS:
        target,x,y = receiver_on_heading(mx,my,targets,k,.16)
        if target in (0,passer) or margin(s,target)>-.5 or direction((x,y),me)!=k:
            continue
        length = 54.4*dist((x,y),me)
        forward = 54.4*(x-mx)
        if not 4.5<=length<=23 or forward < -7:
            continue
        space = min(dist((x,y),pos) for pos in current+predicted)*54.4
        lane = min(lane_gap(me,(x,y),positions) for positions in (current,predicted))*54.4
        if space<3.5 or lane<1.65:
            continue
        score = min(7,lane)+.5*min(10,space)+.20*forward-.12*length+1.25*(head==k)
        choices.append((score,target,k,length,forward,lane,space))
    if not choices:
        return None
    _,target,k,length,forward,lane,space=max(choices)
    target_pos=next((x,y) for shirt,x,y in targets if shirt==target)
    # A first touch can open an angle, but must stay in bounds and keep the outlet reachable.
    touches=[]
    for step in KEYS:
        ux,uy=VECTORS[step]
        pos=(me[0]+.045*ux,me[1]+.045*uy)
        if abs(pos[1])*54.4>33 or pos[0]<-.93:
            continue
        room=min(dist(pos,p)*54.4 for p in predicted)
        open_lane=lane_gap(pos,target_pos,predicted)*54.4
        touches.append((min(room,8)+.4*min(open_lane,6)+.45*ux,step))
    if not touches:
        return None
    return dict(passer=passer,receiver=target,head=k,touch=max(touches)[1],gap=gap,distance=length,
                forward=forward,lane=lane,room=space,depth=(1+s["ball"][0])*54.4)


def still_open(s,previous,receiver):
    if margin(s,receiver)>-.5:
        return None
    mx,my,targets=receivers(s,previous)
    end=next(((x,y) for shirt,x,y in targets if shirt==receiver),None)
    if end is None:
        return None
    head=direction(end,(mx,my))
    if head not in KEYS or receiver_on_heading(mx,my,targets,head,.16)[0]!=receiver:
        return None
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    return head if lane_gap((mx,my),end,rivals)*54.4>=1.1 and min(dist(end,p)*54.4 for p in rivals)>=2.5 else None


def intended(rows,i,mode):
    s=rows[i]["state"]
    n=s["active"]
    if s["mode"]!="normal" or not n or s["possession"]!=[0,n]:
        return None
    start=i
    while start>0:
        z=rows[start-1]["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"]!=s["possession"] or z["active"]!=n:
            break
        start-=1
        if i-start>12:
            return None
    info=read(rows,start)
    if not info or info["depth"]>54.4 or info["gap"]>4.5:
        return None
    aim=info["head"]
    kick=None
    aim_tick=3 if mode=="touch_then_kick" else 0
    for t in range(start,i+1):
        age=t-start
        z=rows[t]["state"]
        if kick is None and age>=aim_tick:
            aim=still_open(z,rows[t-1]["state"],info["receiver"])
        if kick is None and (not aim or margin(z,info["receiver"])>-.5):
            return None
        if age<aim_tick:
            key,phase=info["touch"],"touch"
        elif age==aim_tick and held_key(z)!=aim:
            key,phase=aim,"aim"
        elif kick is None:
            if held_key(z)!=aim:
                return None
            key,phase,kick="p","pass",t
        elif t-kick<=7:
            key,phase=("5" if held_key(z)==aim else aim),"follow"
        else:
            return None
        if t<i and rows[t].get("reply")!=key:
            return None
    return dict(info,button=key,phase=phase,start=start)


def briefing(game,i):
    from player_context import KEY_TO_ACTION,messages_at
    mode=game["features"]["receive_outlet"]["mode"]
    info=intended(game["decisions"],i,mode)
    if info is None:
        return None
    fs=game["features"].copy()
    del fs["receive_outlet"]
    normal=messages_at(dict(game,features=fs),i)[1]["content"]
    if "preference is " not in normal:
        return None
    original=normal.split("preference is ",1)[1][0]
    key=info["button"]
    if key==original:
        return None
    target=info["receiver"]
    title={"touch":f"@ received a pass under pressure. #{target} has room for a layoff.",
           "aim":f"#{target} is still open for a pass out of pressure.",
           "pass":f"@ is facing #{target}. The short passing lane is open.",
           "follow":f"@ has requested the layoff to #{target}."}[info["phase"]]
    name=KEY_TO_ACTION[key].replace("_"," ")
    action={"touch":f"take the ball {name} away from the challenger","aim":f"aim {name} at #{target}",
            "pass":f"play the short pass to #{target}","follow":f"keep the kick aimed at #{target}"}[info["phase"]]
    return f"{title} {original}={KEY_TO_ACTION[original].replace('_',' ')} | {key}={action}",(original,key),info


def messages(game,i):
    c=briefing(game,i)
    if c:
        return [dict(role="system",content=game["features"]["receive_outlet"]["system"]),dict(role="user",content=c[0])]
