"""Estimate whether an outfielder's first registered touch will hold under a close challenge."""
from math import dist,exp

from exposed_recovery import first_touch
from passing_targets import held_key
from phase_controls import keys_for,options
from sampling_protocol import displayed_keys
from tactical_context import direction,xy


def measurements(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    me=xy(s["ours"][n])
    ball=xy(s["ball"])
    rival=min((j for j,on in enumerate(s["theirs_active"]) if j and on),key=lambda j:dist(me,xy(s["theirs"][j])))
    opp=xy(s["theirs"][rival])
    v,w,u=xy(s["ours_direction"][n]),xy(s["theirs_direction"][rival]),xy(s["ball_direction"])
    sign=1 if me[1]>=0 else -1
    lead=lambda p,z,h:(p[0]+z[0]*h,p[1]+z[1]*h)
    before=rows[i-1]["state"]
    old_ball=xy(before["ball"])
    old_me=xy(before["ours"][n])
    old_opp=xy(before["theirs"][rival])
    own_gap=dist(me,ball)*54.4
    their_gap=dist(opp,ball)*54.4
    x=[me[0],abs(me[1]),own_gap,their_gap,dist(me,opp)*54.4,
       (ball[0]-me[0])*54.4,(ball[1]-me[1])*sign*54.4,(opp[0]-ball[0])*54.4,(opp[1]-ball[1])*sign*54.4,
       (u[0]-v[0])*54.4,(u[1]-v[1])*sign*54.4,(u[0]-w[0])*54.4,(u[1]-w[1])*sign*54.4,
       s["ball"][2],s["ball_direction"][2],dist(old_me,old_ball)*54.4-own_gap,
       dist(old_opp,old_ball)*54.4-their_gap,"sprint" in s["sticky"],before["possession"][0]==1,
       held_key(s) in ("4","7","1")]
    for h in (2,4):
        toward=lead(ball,u,h)
        x.extend((dist(lead(me,v,h),toward)*54.4,dist(lead(opp,w,h),toward)*54.4))
    projection=lead(ball,u,2)
    length=max(.01,dist(projection,(-1,0)))
    screen=(projection[0]+1.4/54.4*(-1-projection[0])/length,
            projection[1]-1.4/54.4*projection[1]/length)
    return x,direction(screen,me)


def probability(x,cfg):
    z=cfg["bias"]+sum(w*max(-4,min(4,(v-m)/d)) for v,m,d,w in
                      zip(x,cfg["mean"],cfg["scale"],cfg["weights"],strict=True))
    return 1/(1+exp(-max(-30,min(30,z))))


def messages(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    f=first_touch(rows,i)
    if not f:
        return None
    fs=game["features"].copy()
    cfg=fs.pop("regain_control")
    x,screen=measurements(rows,i)
    if probability(x,cfg["estimate"])<cfg["threshold"]:
        return None
    baseline=messages_at(dict(game,features=fs),i)[-1]["content"]
    controls=keys_for(*options(fs))
    keys=set(displayed_keys(baseline,controls)) | {"5",screen}
    if "sprint" in rows[i]["state"]["sticky"]:
        keys.add("R")
    labels={k:controls[k].replace("_"," ") for k in sorted(keys)}
    labels["5"]="maintain your present movement and watch the touch"
    if screen!="5":
        labels[screen]+=" toward the goal-side of the projected loose ball"
    text=("The game credits @ with a first touch. Ball and challenger movement resemble a brief deflection. "
          "At most one outfield teammate is goal-side. "+" | ".join(k+"="+v for k,v in labels.items()))
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
