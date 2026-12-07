"""Estimate at release which free kicks will reach an opponent without goal-side cover."""
from math import dist, exp, hypot

from restart_mark_runner import intended
from restart_switch_choice import estimate
from short_pass_projection import projected


def features(rows,start,flight):
    s=rows[start]["state"]
    n=intended(rows,start,flight)
    if n is None:
        return
    runner=projected(s,"theirs",n,3)
    x,y=runner
    length=max(.01,hypot(x+54.4,y))
    ux,uy=(-54.4-x)/length,-y/length
    point,_=estimate(rows,start,flight)
    vx,vy=s["ball_direction"][:2]
    toward=(point[0]-x)*ux+(point[1]-y)*uy
    across=abs((point[0]-x)*uy-(point[1]-y)*ux)
    drop_speed=hypot(vx*54.4,vy*83.6)
    values=[length,abs(y),toward,across,drop_speed,s["ball_direction"][2]]
    defenders=[]
    for k,on in enumerate(s["ours_active"]):
        if not k or not on:
            continue
        px,py=projected(s,"ours",k,3)
        dx,dy=px-x,py-y
        ahead=dx*ux+dy*uy
        lateral=abs(dx*uy-dy*ux)
        gap=hypot(ahead-3,lateral)
        defenders.append((gap,k,ahead,lateral,dist((px,py),point)))
    if len(defenders)<2:
        return
    for gap,k,ahead,lateral,ball_gap in sorted(defenders)[:2]:
        values.extend((gap,ahead,lateral,ball_gap,float(k==s["active"])))
    return values


def probability(values,model):
    z=model["coef"][0]+sum(w*max(-6,min(6,(v-m)/d)) for v,m,d,w in
                            zip(values,model["mean"],model["scale"],model["coef"][1:],strict=True))
    return 1/(1+exp(-max(-30,min(30,z))))
