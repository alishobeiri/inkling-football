"""Estimate short-horizon scoring and concession probabilities from a visible match state."""
from math import dist, exp, hypot

from shot_preparation import metres


def features(s):
    x,y=metres(s["ball"])
    vx,vy=metres(s["ball_direction"])
    side=s["possession"][0]
    team=[[metres(p) for p,on in zip(s[col],s[col+"_active"]) if on] for col in ("ours","theirs")]
    goal_dist=[hypot(x-sign*54.4,y) for sign in (1,-1)]
    result=[x/54.4,abs(y)/33.,min(3.,s["ball"][2])/3.,vx,abs(vy),int(s["mode"]!="normal")]
    for owner in (0,1,-1):
        active=int(side==owner)
        result.extend(active*v for v in (1,x/54.4,abs(y)/33.,vx))
        for d in goal_dist:
            result.extend(active*v for v in (max(0,1-d/40),max(0,1-d/20)))
    for players,sign in zip(team,(-1,1)):
        gaps=sorted(dist((x,y),q) for q in players)
        result.extend([min(gaps[0],15)/10,min(gaps[1],25)/10,
                       sum(sign*(px-x)>0 and abs(py-y)<12 for px,py in players)/5])
    return result


def scores(vector,model):
    z=[max(-4,min(4,(v-m)/d)) for v,m,d in zip(vector,model["mean"],model["scale"],strict=True)]
    return [1/(1+exp(-max(-30,min(30,b+sum(w*x for w,x in zip(weights,z,strict=True))))))
            for b,weights in zip(model["bias"],model["weights"],strict=True)]
