"""Read a low pass in flight toward the newly controlled player in our half."""
from math import dist,hypot

from passing_targets import held_key
from running_ball import ball_at
from tactical_context import direction,xy

METRES=54.4


def source(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if (not n or s["possession"][0]!=-1 or s["mode"]!="normal" or s["ball"][2]>1.4
            or s["ball_direction"][2]>.25 or hypot(*xy(s["ball_direction"]))*METRES<.55):
        return None
    for j in range(i-1,max(-1,i-19),-1):
        z=rows[j]["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1:
            return None
        if z["possession"][0]==0:
            passer=z["possession"][1]
            if passer==n or z["ball"][0]>=0:
                return None
            break
    else:
        return None
    # React once, when the engine first gives this receiver control on the loose ball.
    if any(rows[k]["state"]["active"]==n for k in range(j+1,i)):
        return None
    for t in range(j,max(-1,j-11),-1):
        r=rows[t]
        v=r["state"]
        if v["possession"]!=[0,passer] or v["mode"]!="normal" or v["score"]!=s["score"]:
            return None
        if v["active"]==passer and r.get("reply") in ("p","l","h"):
            return passer
    return None


def arrival(position,velocity,trajectory):
    for t,q in enumerate(trajectory,1):
        drift=min(2,t)
        p=position[0]+velocity[0]*drift,position[1]+velocity[1]*drift
        reach=1.3+.72*max(0,t-drift)
        if dist(p,q)*METRES<=reach:
            return t
    return len(trajectory)+1


def race(s):
    n=s["active"]
    me=xy(s["ours"][n])
    v=xy(s["ours_direction"][n])
    path=[ball_at(s,t) for t in range(1,25)]
    first=arrival(me,v,path)
    rivals=[(j,xy(p),xy(w)) for j,(p,w,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if on]
    rival,pressure_time=min(((j,arrival(p,w,path)) for j,p,w in rivals),key=lambda x:x[1])
    t=min(first,24)
    point=path[t-1]
    pressing=path[min(pressure_time,24)-1]
    body=me[0]+1.3*v[0],me[1]+1.3*v[1]
    meet=direction(point,body)
    goal=(-1.,0.)
    gm=max(.001,dist(pressing,goal))
    cover=pressing[0]+.06*(goal[0]-pressing[0])/gm,pressing[1]+.06*(goal[1]-pressing[1])/gm
    escape=direction(cover,body)
    nearest=min(dist(me,p)*METRES for _,p,_ in rivals)
    options=[arrival(xy(p),xy(u),path) for k,(p,u,on) in enumerate(zip(s["ours"],s["ours_direction"],s["ours_active"])) if k!=n and on]
    return dict(ours=first,theirs=pressure_time,rival=rival,help=min(options,default=25),
                x=s["ball"][0]*METRES,wide=abs(xy(s["ball"])[1])*METRES,
                ball_gap=dist(me,xy(s["ball"]))*METRES,close=nearest,speed=hypot(*xy(s["ball_direction"]))*METRES,
                meet=meet,cover=escape,holding_meet=held_key(s)==meet)


def features(f):
    return [f["theirs"]-f["ours"],f["theirs"]-f["help"],f["ours"],f["theirs"],f["ball_gap"],
            f["close"],f["speed"],f["x"],f["wide"],float(f["holding_meet"])]


def probability(f,cfg):
    from math import exp
    z=sum(w*max(-5,min(5,(a-m)/scale)) for a,m,scale,w in zip(features(f),cfg["mean"],cfg["scale"],cfg["weights"]))
    return 1/(1+exp(-max(-30,min(30,z+cfg["bias"]))))


def cover_read(s,f):
    n=s["active"]
    q=ball_at(s,min(f["theirs"],24))
    dx,dy=-1-q[0],-q[1]
    size=max(.001,hypot(dx,dy))
    cover=[]
    for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])):
        if not on or j in (0,n):
            continue
        x,y=xy(p)
        u,v=(x-q[0])*METRES,(y-q[1])*METRES
        along=(u*dx+v*dy)/size
        across=abs(u*dy-v*dx)/size
        if 0<along<min(15,size*METRES) and across<=4:
            cover.append((hypot(u,v),j))
    support=(f"#{min(cover)[1]} covers the inside route" if cover else "No outfielder covers the inside route")
    difference=f["theirs"]-f["ours"]
    if f["ours"]==f["theirs"]==25:
        arrival="The first touch is uncertain"
    elif f["ours"]>24 or f["theirs"]>24:
        arrival="You have the shorter route" if f["ours"]<f["theirs"] else "They have the shorter route"
    elif abs(difference)<=2:
        arrival="Estimated arrival times are within 0.2 seconds"
    else:
        who="You" if difference>0 else "They"
        arrival=f"{who} may arrive {abs(difference)/10:.1f} seconds earlier"
    return arrival+". "+support+"."


def briefing(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["possession"][0]!=-1 or not s["active"]:
        return None
    cfg=game["features"]["pass_reception_race"]
    for start in range(i,max(-1,i-5),-1):
        prev=rows[start]["state"]
        if prev["score"]!=s["score"] or prev["mode"]!="normal" or prev["possession"][0]!=-1 or prev["active"]!=s["active"]:
            return None
        passer=source(rows,start)
        if passer is not None:
            break
    else:
        return None
    initial=race(prev)
    risk=probability(initial,cfg["forecast"])
    if risk<cfg.get("min_risk",.5):
        return None
    controls=keys_for(*options(game["features"]))
    if i==start:
        base=game["features"].copy()
        del base["pass_reception_race"]
        original=messages_at(dict(game,features=base),i)[-1]["content"]
        labels={k:controls[k].replace("_"," ") for k in displayed_keys(original,controls)}
        labels[initial["meet"]]="meet the ball along its path"
        cover=initial["cover"]
        if cover!=initial["meet"]:
            labels[cover]="get between their likely first touch and our goal"
        order=list(labels)
        if (s["active"]+s["steps_left"])%2:
            order.reverse()
        if cfg.get("inside_cover"):
            warning="High interception risk." if risk>=.5 else "No high-risk warning."
            read=warning+" "+cover_read(s,initial)
        else:
            read=("They have a head start" if initial["theirs"]+2<initial["ours"] else "You may still reach it")+"."
        return (f"Our #{passer} played the ball from our half. You now control #{s['active']}. "
                f"The ball is loose. Their #{initial['rival']} can cut it out. {read} "
                +" | ".join(f"{k}={labels[k]}" for k in order),tuple(order),"opening",initial)
    first=rows[start].get("reply")
    if first==initial["meet"]:
        route="meet"
    elif first==initial["cover"]:
        route="cover"
    else:
        return None
    for t in range(start+1,i+1):
        z=rows[t]["state"]
        if z["ball"][2]>1.4:
            return None
        f=race(z)
        key=f[route]
        other="x" if key=="5" else "5"
        if t==i:
            label="step to the incoming ball" if route=="meet" else "cover the inside of their likely touch"
            alternate="release direction" if other=="x" else "keep the current run"
            return f"{key}={label} | {other}={alternate}",(key,other),route,f
        if rows[t].get("reply")!=key:
            return None


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["pass_reception_race"]["system"]),
                dict(role="user",content=cue[0])]
