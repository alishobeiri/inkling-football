"""Let Inkling draw a challenger and circulate through an open teammate while leading."""
from functools import lru_cache
from math import dist

from passing_targets import held_key,receiver_on_heading
from tactical_context import KEYS,direction,lane_gap,xy

M=54.4
GUIDE=("We attack right. While leading, keep the ball when a clear chance to score is unavailable. "
       "If an opponent is still some way away, slowing down can draw him out. Play before he can tackle. "
       "Prefer an open teammate who has another pass on. A short pass may need a direction during the "
       "kick. Choose one displayed button on every decision.")


def owner(s):
    n=s["active"]
    return n if (n and s["possession"]==[0,n] and s["mode"]=="normal"
                 and s["score"][0]>s["score"][1] and -.76<s["ball"][0]<.55) else None


def shape(s,team,steps):
    return tuple((j,(p[0]+steps*v[0],p[1]+steps*v[1])) for j,(p,v,on) in enumerate(zip(
        map(xy,s[team]),map(xy,s[team+"_direction"]),s[team+"_active"])) if on)


@lru_cache(maxsize=4096)
def passing_route(n,ours,rivals,offside,held):
    team=dict(ours)
    start=team[n]
    targets=[(j,*p) for j,p in ours if j!=n]
    candidates=[]
    for aim in KEYS:
        j,x,y=receiver_on_heading(*start,targets,aim,.16)
        end=x,y
        length=dist(start,end)*M
        if (not j or direction(end,start)!=aim or x>offside or x<-.78 or not 5<=length<=22
                or x<start[0]-.28 or x<-.55 and abs(y)<.22 and x<start[0]):
            continue
        space=min(dist(end,q) for q in rivals)*M
        lane=lane_gap(start,end,rivals)*M
        if space<4 or lane<2.3:
            continue
        outlets=[]
        for k,dest in ours:
            if k in (0,j,n) or dest[0]>max(x,offside) or dest[0]<-.8 or not 6<dist(end,dest)*M<24:
                continue
            width=lane_gap(end,dest,rivals)*M
            room=min(dist(dest,q) for q in rivals)*M
            if width>=2.5 and room>=3.5:
                outlets.append((min(width,8)+.5*min(room,8)+.04*(dest[0]-x)*M,k))
        if outlets:
            continuation,k=max(outlets)
            value=(min(lane,9)+min(space,10)*.65+min(continuation,12)*.35
                   -abs(length-12)*.16+(x-start[0])*M*.1+.55*(held==aim))
            candidates.append((value,j,k,aim))
    if candidates:
        _,j,k,aim=max(candidates)
        return j,k,aim


def route(s):
    n=s["active"]
    ours=shape(s,"ours",3)
    rivals=tuple(p for _,p in shape(s,"theirs",3))
    offside=max(0,s["ball"][0],sorted(p[0] for p,on in zip(s["theirs"],s["theirs_active"]) if on)[-2])-.008
    return passing_route(n,ours,rivals,offside,held_key(s))


def pressure(s):
    me=xy(s["ours"][s["active"]])
    return min(dist(me,xy(p))*M for p,on in zip(s["theirs"],s["theirs_active"]) if on)


def anchor(rows,i):
    s=rows[i]["state"]
    n=owner(s)
    if n is None:
        return None
    age=0
    while age<38 and i>age:
        z=rows[i-age-1]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"]!=[0,n] or z["active"]!=n:
            break
        age+=1
    if age<2:
        return None
    # One opening on the third control tick. Long carries can open another every two seconds.
    delta=(20-s["steps_left"]%20)%20
    j=i-delta if age-delta>=22 else i-age+2
    if i-j>16:
        return None
    z=rows[j]["state"]
    if owner(z)!=n or not 4<=pressure(z)<=14:
        return None
    for r in rows[max(0,j-7):j]:
        if r["state"]["possession"]==[0,n] and r.get("reply") in ("p","h","s","l"):
            return None
    return j


def briefing(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    j=anchor(rows,i)
    if j is None:
        return None
    mode=game["features"]["circulation"]["mode"]
    first=rows[j]["state"]
    plan=route(first)
    if not plan:
        return None
    key=("p" if mode=="immediate" else "R" if "sprint" in first["sticky"]
         else "x" if held_key(first) else "5")
    s=rows[i]["state"]
    if i==j:
        base=game["features"].copy()
        del base["circulation"]
        normal=messages_at(dict(game,features=base),i)[-1]["content"]
        controls=keys_for(*options(base))
        opts={k:controls[k].replace("_"," ") for k in displayed_keys(normal,controls)}
        opts[key]="play the open short pass" if mode=="immediate" else "slow down and draw the challenger"
        order=list(opts)
        if (s["steps_left"]+s["active"])%2:
            order.reverse()
        target,third,_=plan
        progress=(s["ours"][target][0]-s["ours"][s["active"]][0])*M
        where="ahead" if progress>4 else "in support" if progress < -4 else "square"
        nearest="within 7 m" if pressure(s)<7 else "7 to 14 m away"
        return (f"We lead. Challenger {nearest}. #{target} is open {where} and has a lane to #{third}. "+
                " | ".join(f"{k}={opts[k]}" for k in order),tuple(order),dict(phase="opening",key=key,target=plan[0]))
    if rows[j]["reply"]!=key:
        return None
    kick=j if mode=="immediate" else None
    for t in range(j+1,i+1):
        z=rows[t]["state"]
        if kick is not None:
            if t-kick>6:
                return None
            target,_,aim=plan
            # A direction on the first tick after a kick selects the outlet during wind-up.
            expect="5" if held_key(z)==aim else aim
            if t==i:
                if expect!="5":
                    return f"Short pass started. {aim}=aim at the outlet | 5=keep current aim",(aim,"5"),dict(phase="aim",key=aim,target=target)
                return "The outlet is lined up. 5=keep the aim | x=release direction",("5","x"),dict(phase="follow",key="5",target=target)
            if rows[t]["reply"]!=expect:
                return None
        else:
            plan=route(z)
            if not plan:
                return None
            wait="x" if held_key(z) else "5"
            release=pressure(z)<=4.5 or t-j>=9
            if t==i:
                line=("The defender has closed. " if pressure(z)<=4.5 else "The passing lane is open. " if release else "There is time before contact. ")
                if release:
                    # Retain a movement option if the player judges the pass unsafe.
                    return line+"p=release the short pass | 6=carry forward",("p","6"),dict(phase="release",key="p",target=plan[0])
                return line+f"{wait}=wait for the challenger | p=release the short pass",(wait,"p"),dict(phase="draw",key=wait,target=plan[0])
            if rows[t]["reply"]=="p":
                kick=t
            elif release or rows[t]["reply"]!=wait:
                return None


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["circulation"]["system"]),
                dict(role="user",content=cue[0])]
