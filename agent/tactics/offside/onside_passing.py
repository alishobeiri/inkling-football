"""Show when the intended receiver is beyond the line and another pass can stay onside."""
from math import hypot

from concession_risk import messages as ranked
from decision_menu import options as field_options
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import ACTION_KEYS,KEY_TO_ACTION
from tactical_context import KEYS,lane_gap,xy

GUIDE=("You control @, attacking right. A teammate beyond both the ball and the second-last opponent "
       "when you play the pass can be offside. The intended receiver is estimated from where @ is facing. "
       "Keep the attack alive. Carry into space or find an onside teammate. A direction sets up a pass "
       "and the pass button delivers it. Choose one displayed button.")
POWER={"p":.16,"l":.38,"h":.44}

def margin(s,n):
    line=max(0,s["ball"][0],sorted(p[0] for p,on in zip(s["theirs"],s["theirs_active"]) if on)[-2])
    return (s["ours"][n][0]-line)*54.4

def outlet(s,options,head):
    mx,my,targets=options
    opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    best=None
    for k in KEYS:
        n,x,y=receiver_on_heading(mx,my,targets,k,.16)
        length=hypot(x-mx,y-my)*54.4
        if not n or margin(s,n)>-1 or not 4<length<25 or x<mx-.22:continue
        space=min(hypot(ox-x,oy-y)*54.4 for ox,oy in opponents)
        lane=lane_gap((mx,my),(x,y),opponents)*54.4
        if space<3.2 or lane<1.8:continue
        value=(x-mx)*54.4+.65*min(9,space)+.7*min(7,lane)+2*(k==head)-.12*length
        if best is None or value>best[0]:best=(value,k,n)
    return best

def situation(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:return None
    head=held_key(s)
    if head is None:return None
    original=ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if original not in POWER:return None
    options=receivers(s,rows[i-1]["state"] if i else None)
    rec,_,_=receiver_on_heading(*options,head,POWER[original])
    if not rec or margin(s,rec)<=1:return None
    field=field_options(s)[1]
    carry=next((k for k,name in field if name=="carry through open lane"),None)
    if carry is None:return None
    if carry==head:carry="5"
    other=None if game["features"]["onside_passing"]["strategy"]=="carry" else outlet(s,options,head)
    return dict(pass_key=original,carry=carry,other=other,head=head,margin=margin(s,rec),receiver=rec)

def briefing(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:return None
    head=held_key(s)
    prev=rows[i-1] if i else None
    if (prev and game["features"]["onside_passing"]["strategy"]=="outlet" and head
            and prev.get("reply")==head and prev["state"]["active"]==n and prev["state"]["possession"]==[0,n]):
        old=situation(game,i-1)
        if old and old["other"] and old["head"]!=head and old["other"][1]==head:
            options=receivers(s,prev["state"]);now=receiver_on_heading(*options,head,.16)
            if now[0]==old["other"][2] and margin(s,now[0])<-.5:
                lane=lane_gap(options[:2],now[1:],[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on])
                if lane*54.4>1.5:
                    return "You turned toward the onside teammate. The short passing lane is still open. 5=carry on this heading | p=play the short pass now",("5","p")
    f=situation(game,i)
    if f is None:return None
    k=f["pass_key"];c=f["carry"];other=f["other"]
    labels={k:KEY_TO_ACTION[k].replace("_"," ")+" toward the runner beyond the line",
            c:"keep carrying" if c=="5" else "carry "+KEY_TO_ACTION[c].replace("_"," ")+" into space"}
    if other:
        _,turn,who=other
        if turn==head:
            labels["p"]="play the short pass to an onside teammate"
        else:
            labels[turn]="turn toward an onside teammate for a short pass"
    line="over 3 m" if f["margin"]>3 else "1–3 m"
    cue=f"Your likely receiver is {line} beyond the offside line. "
    keys=tuple(k for k in ACTION_KEYS if k in labels)
    return cue+" | ".join(f"{k}={labels[k]}" for k in keys),keys

def messages(game,index):
    cue=briefing(game,index)
    if cue:return [dict(role="system",content=game["features"]["onside_passing"]["system"]),dict(role="user",content=cue[0])]
