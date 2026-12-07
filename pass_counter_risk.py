"""Describe a pass and the cover available if the opposition cuts it out."""
from math import dist,hypot

import numpy as np

from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import KEYS,direction,lane_gap,xy
from turnover_steps import VECTORS

GUIDE=("You control @ and attack right. Judge the likely receiver, the passing lane, and what happens if the ball "
       "is lost. A central turnover that leaves opponents running at our goal is especially costly. A through ball "
       "or cross can justify the risk when it creates a real chance. Choose one displayed button.")


def ready(rows,i):
    s=rows[i]["state"]
    if not s["active"] or s["mode"]!="normal" or s["possession"]!=[0,s["active"]] or not held_key(s):
        return False
    for j in range(i-1,max(-1,i-13),-1):
        z=rows[j]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"]!=s["possession"] or z["active"]!=s["active"]:
            break
        if rows[j].get("reply") in ("s","p","l","h"):
            return False
    return True


def pass_facts(rows,i,key,aim=None):
    s=rows[i]["state"]
    n=s["active"]
    me=xy(s["ours"][n])
    head=held_key(s) if aim is None else aim
    mx,my,targets=receivers(s,rows[i-1]["state"] if i else None)
    shirt,x,y=receiver_on_heading(mx,my,targets,head,POWER[key])
    end=x,y
    opponents=[(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    rivals=[p for p,_ in opponents]
    future=[(a+4*u,b+4*v) for (a,b),(u,v) in opponents]
    friends=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,shirt,n)]
    reference=((x+mx)*.5,(y+my)*.5)
    cover=sum(p[0]<reference[0] and abs(p[1]-reference[1]*.5)<.38 for p in friends)
    runners=sum(p[0]<reference[0]+.10 and abs(p[1]-reference[1]*.5)<.38 for p in rivals[1:])
    spare=sorted((p[0]-reference[0])*54.4 for p in friends) or [55.]
    gap=min(dist(me,p) for p in rivals)*54.4
    room=min(dist(end,p) for p in rivals)*54.4
    channel=min(20,lane_gap(me,end,rivals)*54.4)
    flank=1 if my>=0 else -1
    ux,uy=xy(s["ours_direction"][n])
    vx,vy=xy(s["ours_direction"][shirt])
    h0,h1=VECTORS[head]
    vec=np.asarray([key=="p",key=="l",key=="h",mx*54.4,abs(my)*54.4,x*54.4,y*54.4*flank,
         (x-mx)*54.4,dist(me,end)*54.4,(y-my)*54.4*flank,room,channel,gap,
         min(dist(end,p) for p in future)*54.4,min(20,lane_gap(me,end,future)*54.4),
         min(dist(me,p) for p in future)*54.4,h0,h1*flank,ux*54.4,uy*54.4*flank,vx*54.4,vy*54.4*flank,
         margin(s,shirt),shirt==0,cover,runners,cover-runners,spare[0],spare[min(1,len(spare)-1)],
         dist(xy(s["ours"][0]),reference)*54.4,"sprint" in s["sticky"],"dribble" in s["sticky"],
         s["ball"][2],dist(xy(s["ball"]),me)*54.4],dtype=np.float32)
    return vec,dict(receiver=shirt,room=room,lane=channel,pressure=gap,cover=cover,runners=runners,
                    end=end,head=head,onside=margin(s,shirt)<=0,progress=(x-mx)*54.4)


def predictions(x,params):
    z=((np.asarray(x)-params["mean"])/params["scale"]).clip(-6,6)
    for j in (0,1):
        z=np.maximum(0,z@params[f"w{j}"]+params[f"b{j}"])
    p=1/(1+np.exp(-(z@params["w2"]+params["b2"]).clip(-28,28)))
    return np.stack((p[...,0],p[...,0]*p[...,1],p[...,2]),axis=-1)


def safer_option(game,i):
    from opponent_receiver import weights
    from player_context import messages_at
    rows=game["decisions"]
    if not ready(rows,i):
        return None
    s=rows[i]["state"]
    fs=game["features"].copy()
    cfg=fs.pop("pass_counter_risk")
    normal=messages_at(dict(game,features=fs),i)[1]["content"]
    if "preference is " not in normal:
        return None
    usual=normal.split("preference is ",1)[1][0]
    if usual not in POWER:
        return None
    model=weights(cfg["path"],cfg["sha256"])
    x,original=pass_facts(rows,i,usual)
    lose,danger,upside=predictions(x,model)
    if danger<cfg["threshold"] or upside>danger+.06:
        return None
    options=[]
    for k in POWER:
        if k==usual:
            continue
        x,info=pass_facts(rows,i,k)
        loss,risk,attack=predictions(x,model)
        if (not info["onside"] or not info["receiver"] or info["room"]<2.2 or
                risk>danger-.035 or risk>.75*danger or attack<upside-.04 or loss>lose+.04):
            continue
        options.append((float(attack-2*risk-.15*loss),k,info))
    if cfg["mode"]=="outlet" and original["pressure"]>=2.6:
        for aim in KEYS:
            if aim==original["head"]:
                continue
            x,info=pass_facts(rows,i,"p",aim)
            length=dist(xy(s["ours"][s["active"]]),info["end"])*54.4
            if (not info["receiver"] or not info["onside"] or info["lane"]<2.8 or info["room"]<4.5
                    or not 5<=length<=23 or info["progress"]< -5 or direction(info["end"],xy(s["ours"][s["active"]]))!=aim):
                continue
            loss,risk,attack=predictions(x,model)
            if risk<=.65*danger and loss<lose and attack>=upside-.03:
                options.append((float(attack-2*risk-.15*loss-.025),aim,info))
    if not options:
        return None
    _,k,info=max(options,key=lambda item:item[0])
    return dict(usual=usual,button=k,receiver=info["receiver"],lane=original["lane"],room=original["room"],
                cover=original["cover"],runners=original["runners"],danger=float(danger),upside=float(upside))


def briefing(game,i):
    from player_context import KEY_TO_ACTION,messages_at
    rows=game["decisions"]
    s=rows[i]["state"]
    if not s["active"] or s["mode"]!="normal" or s["possession"]!=[0,s["active"]]:
        return None
    cfg=game["features"]["pass_counter_risk"]
    if cfg.get("only_when_ahead") and s["score"][0]<=s["score"][1]:
        return None
    # Recheck the receiver, the held direction and the live passing lane after a turn.
    if i and cfg["mode"]=="outlet" and rows[i-1].get("reply") in KEYS and held_key(s)==rows[i-1]["reply"]:
        prev=rows[i-1]["state"]
        if prev["active"]==s["active"] and prev["possession"]==s["possession"] and prev["score"]==s["score"] and ready(rows,i-1):
            old=safer_option(game,i-1)
            if old and old["button"]==held_key(s):
                vec,info=pass_facts(rows,i,"p")
                from opponent_receiver import weights
                _,risk,_=predictions(vec,weights(cfg["path"],cfg["sha256"]))
                if (info["receiver"]==old["receiver"] and info["onside"] and info["lane"]>=2.
                        and info["room"]>=3. and risk<old["danger"]):
                    fs=game["features"].copy()
                    fs.pop("pass_counter_risk")
                    usual=messages_at(dict(game,features=fs),i)[1]["content"]
                    if "preference is " in usual:
                        k=usual.split("preference is ",1)[1][0]
                        if k!="p":
                            return (f"The outlet you turned toward is still free. p=play the short pass | "
                                    f"{k}={KEY_TO_ACTION[k].replace('_',' ')}"),("p",k),dict(button="p",phase="outlet pass")
    info=safer_option(game,i)
    if not info:
        return None
    k,usual=info["button"],info["usual"]
    issue=("an opponent is in the lane" if info["lane"]<2.5 else
           "the likely receiver is closely marked" if info["room"]<3.5 else "this pass has often led to counters")
    cover=("their runners outnumber our covering players" if info["runners"]>info["cover"] else
           "we have one or fewer central players covering" if info["cover"]<=1 else "we have cover behind the ball")
    name=KEY_TO_ACTION[k].replace("_"," ")
    alternate=f"turn {name} toward a free short outlet" if k in KEYS else f"{name} toward a lower-risk outlet"
    prompt=(f"After a turnover here, they could attack our box. With the usual pass, {issue}. "
            f"{cover.capitalize()}. {k}={alternate} | {usual}={KEY_TO_ACTION[usual].replace('_',' ')} as usual")
    return prompt,(k,usual),dict(info,phase="choose")


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["pass_counter_risk"]["system"]),dict(role="user",content=cue[0])]
