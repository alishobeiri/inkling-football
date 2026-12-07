"""Find a short outlet that can keep possession through a second pass."""
from math import dist

from circulation import shape
from onside_passing import margin
from passing_targets import held_key,receiver_on_heading
from tactical_context import KEYS,direction,lane_gap,xy

M=54.4


def route(s):
    n=s["active"]
    ours=dict(shape(s,"ours",3))
    if n not in ours or len(ours)<3:
        return None
    rivals=[q for _,q in shape(s,"theirs",3)]
    current=[q for _,q in shape(s,"theirs",0)]
    me=ours[n]
    others=[(j,*p) for j,p in ours.items() if j!=n]
    choices=[]
    for aim in KEYS:
        j,x,y=receiver_on_heading(*me,others,aim,.16)
        q=x,y
        length=dist(me,q)*M
        if (not j or direction(q,me)!=aim or not 4<=length<=22 or margin(s,j)>0
                or x<-.84 and x<me[0] and abs(y)<.19):
            continue
        gap=min(dist(q,z) for z in rivals+current)*M
        lane=min(lane_gap(me,q,team) for team in (rivals,current))*M
        if gap<3 or lane<1.7:
            continue
        options=[]
        next_others=[(k,*p) for k,p in ours.items() if k!=j]
        for next_aim in KEYS:
            k,x2,y2=receiver_on_heading(*q,next_others,next_aim,.16)
            dest=x2,y2
            if (not k or direction(dest,q)!=next_aim or not 4<=dist(q,dest)*M<=23
                    or margin(s,k)>0 or x2<-.84 and x2<x and abs(y2)<.19):
                continue
            space=min(dist(dest,z) for z in rivals)*M
            width=lane_gap(q,dest,rivals)*M
            if space>=3.5 and width>=2:
                options.append((min(space,9)*.7+min(width,7),k))
        if options:
            exit_score,k=max(options)
            # Reward time on the ball and a next pass, without a bonus for going forward.
            rank=(min(gap,9)+min(lane,7)*.9+min(exit_score,11)*.45-.17*abs(length-11)
                  +.8*(held_key(s)==aim))
            choices.append((rank,j,k,aim,(x-me[0])*M,gap,lane))
    if choices:
        _,j,k,aim,dx,gap,lane=max(choices)
        return dict(target=j,next_target=k,aim=aim,dx=round(dx,2),space=round(gap,2),lane=round(lane,2))


def retain(rows):
    """Measure one uninterrupted possession. Resolve a loose ball using the next controlling touch."""
    from passing_reward import passing_stats
    first=rows[0]["state"]
    end=next((i for i,r in enumerate(rows) if r["state"]["mode"]!="normal"
              or r["state"]["score"]!=first["score"] or r["state"]["possession"][0]==1),len(rows))
    def retained(t):
        if end<=t or len(rows)<=t:
            return False
        return any(r["state"]["possession"][0]==0 for r in rows[t:end])
    stop=min(end,50,len(rows)-1)
    passes=passing_stats(dict(frames=rows[stop]["frame"],decisions=rows[:stop],final_state=rows[stop]["state"]))["completed"]
    return dict(two=retained(20),five=retained(50),two_passes=passes>=2,passes=passes)


def next_receiver(rows,score,passer):
    for r in rows:
        s=r["state"]
        side,owner=s["possession"]
        if s["mode"]!="normal" or s["score"]!=score or side==1:
            return None
        if side==0 and owner!=passer:
            return owner


def planned_reception(game,i):
    """Find the first other teammate to control a planned pass, allowing a loose-ball interval."""
    from circulation import briefing
    rows=game["decisions"]
    s=rows[i]["state"]
    n=s["active"]
    if not i or not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return None
    if rows[i-1]["state"]["possession"]==[0,n]:
        return None
    passer=None
    for t in range(i-1,max(-1,i-41),-1):
        old=rows[t]["state"]
        if old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"][0]==1:
            break
        if old["possession"][0]==-1:
            continue
        owner=old["possession"][1]
        if owner==n or (passer is not None and passer!=owner):
            break
        passer=owner
        key=rows[t].get("reply")
        if key in ("h","l","s") and old["active"]==owner:
            break
        if key=="p" and old["active"]==owner:
            cue=briefing(game,t)
            if cue and cue[2]["phase"] in ("draw","release"):
                return dict(passer=owner,requested=cue[2]["target"],pass_tick=t)
            break


def followup(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return None
    j=i
    while j and rows[j-1]["state"]["possession"]==[0,n] and rows[j-1]["state"]["mode"]=="normal":
        if i-j>=6 or rows[j-1]["state"]["active"]!=n:
            return None
        j-=1
    source=planned_reception(game,j)
    if not source:
        return None
    plan=route(rows[j]["state"])
    if not plan:
        return None
    if i==j:
        fs=game["features"].copy()
        del fs["possession_followup"]
        ordinary=messages_at(dict(game,features=fs),i)[-1]["content"]
        controls=keys_for(*options(fs))
        labels={k:controls[k].replace("_"," ") for k in displayed_keys(ordinary,controls)}
        where="behind" if plan["dx"] < -3 else "square" if plan["dx"]<=3 else "ahead"
        labels["p"]=f"play short to #{plan['target']} {where}"
        hold=held_key(s)
        if hold:
            labels["5"]="keep your current movement"
        else:
            labels["5"]="hold the ball"
        order=list(labels)
        if (n+s["steps_left"])%2:
            order.reverse()
        return (f"Our #{source['passer']} found you. #{plan['target']} has space {where}, with another lane to "
                f"#{plan['next_target']}. We lead. "+" | ".join(f"{k}={labels[k]}" for k in order),
                tuple(order),dict(phase="receive",**plan))
    if rows[j]["reply"]!="p":
        return None
    for t in range(j+1,i+1):
        aim=plan["aim"]
        key="5" if held_key(rows[t]["state"])==aim else aim
        if t==i:
            if key=="5":
                return "Outlet lined up. 5=keep the aim | x=release direction",("5","x"),dict(phase="hold",**plan)
            return f"Second pass started. {key}=aim for the outlet | 5=keep your current aim",(key,"5"),dict(phase="aim",**plan)
        if rows[t].get("reply")!=key:
            return None


def messages(game,i):
    if cue:=followup(game,i):
        return [dict(role="system",content=game["features"]["possession_followup"]["system"]),
                dict(role="user",content=cue[0])]
