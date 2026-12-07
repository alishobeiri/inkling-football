"""Estimate short-term possession for a movement input at a contested first touch."""
from math import dist, hypot

from passing_targets import held_key
from short_pass_projection import UNIT, projected
from shot_preparation import metres


def predictors(s, heading):
    n=s["active"];me=metres(s["ours"][n]);run=metres(s["ours_direction"][n])
    ball=metres(s["ball"]);flight=metres(s["ball_direction"])
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    marker=min(rivals,key=lambda j:dist(me,metres(s["theirs"][j])))
    ux,uy=UNIT[heading]
    held=UNIT.get(held_key(s),(0.,0.))
    align=held[0]*ux+held[1]*uy
    dot=lambda vector:vector[0]*ux+vector[1]*uy
    def bearing(point):
        x,y=point[0]-me[0],point[1]-me[1]
        return dot((x,y))/max(.2,hypot(x,y))
    out=[ux, dot(run), align, align**2, bearing(ball), bearing(metres(s["theirs"][marker])),dot(flight)]
    for t in (1,3,6):
        # Compare headings after allowing for the runner's existing momentum.
        loc=(me[0]+.6*t*run[0]+.32*t*ux,me[1]+.6*t*run[1]+.32*t*uy)
        arrival=(ball[0]+t*flight[0],ball[1]+t*flight[1])
        there=[projected(s,"theirs",j,t) for j in rivals]
        to_ball=min(10.,dist(loc,arrival));gap=min(8.,min(dist(loc,q) for q in there))
        opponent=min(10.,min(dist(arrival,q) for q in there))
        out.extend((to_ball,gap,min(5.,max(-5.,opponent-to_ball)),max(0.,2.-to_ball),max(0.,2.-gap)))
    # How the best direction changes when we already control the ball, are sprinting or have a high ball.
    indicators=(s["possession"][0]==0,"sprint" in s["sticky"],min(1.,s["ball"][2]),min(1.,dist(me,ball)/4))
    return out+[x*z for z in indicators for x in out]


def scores(s,model):
    result={}
    for k in UNIT:
        terms=predictors(s,k)
        result[k]=sum(a*b for a,b in zip(terms,model["weights"],strict=True))
    return result
