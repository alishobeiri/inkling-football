"""Estimate the advantage of asking the defensive specialist before choosing a button."""
from math import dist

from shot_preparation import metres


def features(s,key):
    n=s["active"];carrier=s["possession"][1]
    ball=metres(s["theirs"][carrier]);me=metres(s["ours"][n]);vel=metres(s["theirs_direction"][carrier])
    touch=(ball[0]+3*vel[0],ball[1]+3*vel[1])
    gap=dist(me,touch)
    help_gap=min(dist(metres(p),touch) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (n,0))
    return [ball[0]+54.4,abs(ball[1]),me[0]-ball[0],gap,help_gap,help_gap-gap,vel[0],
            metres(s["ours"][0])[0]+54.4,min(2,max(-2,s["score"][0]-s["score"][1])),
            int(key in "147"),int(key=="w"),int(key=="t"),int(key in "rR"),int(n in (1,2,3,4))]


def expected_gain(s,original,model):
    x=features(s,original)
    return model["bias"]+sum(w*max(-3,min(3,(v-m)/q)) for w,v,m,q in
                              zip(model["weights"],x,model["mean"],model["scale"],strict=True))
