"""Give the receiver an immediate moving outlet when a marker is closing."""
from math import dist, hypot

from passing_targets import held_key
from player_pass_value import place
from phase_controls import keys_for
from sampling_protocol import DELIBERATION,MENU_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import metres

SYSTEM=("You control @ and attack the right goal. On receiving a pass, keep the next action moving. "
        "A closing defender can reach a stationary receiver during the kicking animation. Take a first touch "
        "into a reachable lane or move the ball immediately when the pass can beat the pressure. "
        +DELIBERATION+MENU_SUFFIX)
LABELS=keys_for(True,True,True)


def received(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][2]>1.3:
        return
    for j in range(i-1,max(-1,i-38),-1):
        r=rows[j];prev=r["state"];team,player=prev["possession"]
        if team==1 or prev["mode"]!="normal" or s["score"]!=prev["score"]:
            return
        if team<0:
            continue
        if player==n:
            return
        # A different teammate last controlled it. A recent pass request distinguishes
        # a plausible incoming pass from a loose benefit of a tackle.
        for k in range(j,max(-1,j-16),-1):
            pre=rows[k]["state"]
            if pre["possession"]!=[0,player] or pre["score"]!=s["score"] or pre["mode"]!="normal":
                break
            if rows[k]["reply"] in ("p","h","l") and pre["active"]==player:
                return player
        return


def lane(s):
    n=s["active"];p=metres(s["ours"][n]);v=metres(s["ours_direction"][n])
    opponents=[j for j,on in enumerate(s["theirs_active"]) if on]
    def room(q,t):
        return min(dist(q,projected(s,"theirs",j,t)) for j in opponents)
    gap=room(p,0)
    if gap>6.5 or dist(p,metres(s["ball"]))>3:
        return
    best=None
    for k,(dx,dy) in UNIT.items():
        end=(p[0]+1.5*v[0]+2.5*dx,p[1]+1.5*v[1]+2.5*dy)
        if abs(end[0])>52.5 or abs(end[1])>32.5 or (end[0]<-44 and end[0]<p[0] and abs(end[1])<8):
            continue
        mid=((p[0]+end[0])/2,(p[1]+end[1])/2)
        clearance=room(end,5)
        score=min(room(mid,2.5),clearance)+.3*dx+.4*(dx*v[0]+dy*v[1])
        candidate=(score,k,clearance)
        if best is None or candidate>best:
            best=candidate
    if best and best[2]>=2:
        return best[1],gap,best[2],10*hypot(*v)


def choice(rows,i,key,mode):
    s=rows[i]["state"]
    if mode=="continue":
        for j in range(i-1,max(-1,i-6),-1):
            prev=rows[j];old=prev["state"]
            if s["mode"]!="normal" or old["score"]!=s["score"] or old["active"]!=s["active"] or s["possession"]!=[0,s["active"]]:
                break
            tag=prev.get("target_comparison",{})
            if tag.get("moving_receipt")=="start":
                move=tag["move"]
                if prev["reply"]!=move or any(r["reply"] not in (move,"5") for r in rows[j+1:i]):
                    break
                if key==move or (key=="5" and held_key(s)==move):
                    return
                p=projected(s,"ours",s["active"],2);dx,dy=UNIT[move]
                gap=min(dist((p[0]+1.8*dx,p[1]+1.8*dy),projected(s,"theirs",k,3)) for k,on in enumerate(s["theirs_active"]) if on)
                if gap<1.7:
                    break
                return (f"@ is carrying after receiving. Projected room along the chosen route {gap:.1f} m. "
                        f"{move}=continue the first touch | {key}={LABELS[key].replace('_',' ')}",
                        dict(moving_receipt="follow",original=key,start=j))
    sender=received(rows,i)
    if sender is None or not (f:=lane(s)):
        return
    move,gap,space,speed=f
    if key==move or (key=="5" and held_key(s)==move):
        return
    text=(f"@ #{s['active']} ({place(s,s['active'])}) has just received from #{sender}. "
          f"Speed {speed:.1f} m/s. Nearest opponent {gap:.1f} m. ")
    labels=(f"{key}={LABELS[key].replace('_',' ')} now",
            f"{move}=take the ball {LABELS[move].replace('_',' ')} into {space:.1f} m of projected room")
    if (s["steps_left"]+s["active"])%2:
        labels=labels[::-1]
    return text+" | ".join(labels),dict(moving_receipt="start",original=key,move=move,sender=sender)
