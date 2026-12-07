"""Observable alternatives for a single intervention near our own goal."""
from math import dist, hypot
from statistics import median

from passing_targets import held_key
from tactical_context import direction,xy

METRES=54.4
MOVES=("switch","meet","block","challenge","brake")


def situation(s):
    side,owner=s["possession"];n=s["active"]
    if s["mode"]!="normal" or side==0 or n==0 or not s["ours_active"][n]:
        return None
    bx,by=xy(s["ball"]);depth=(1+bx)*METRES;width=abs(by)*METRES
    if depth>26 or width>31 or (depth>16.5 and width>15) or (depth>13 and width>20.2):
        return None
    field={i:xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i and on}
    if len(field)<2:return None
    # A loose ball in the danger area can be an incoming shot, a cross or
    # a rebound. Skip balls which are travelling away without an opponent.
    if side==1:
        cx,cy=xy(s["theirs"][owner]);vx,vy=xy(s["theirs_direction"][owner])
    else:
        cx,cy=bx,by;vx,vy=xy(s["ball_direction"])
        if vx>.012 and abs(vy)<.01:return None
    me=field[n];dx,dy=xy(s["ours_direction"][n]);origin=(me[0]+dx,me[1]+dy)
    gaps={i:METRES*dist(p,(cx,cy)) for i,p in field.items()}
    other=min((i for i in field if i!=n),key=gaps.get)
    near=gaps[n];reach=min(5,max(1,round(near/1.8)))
    intercept=(max(-.99,min(.99,cx+reach*vx)),max(-.62,min(.62,cy+reach*vy)))
    # Occupy the shooting line a few metres goal-side of the predicted touch.
    gx,gy=-1.-intercept[0],-intercept[1];length=max(.015,hypot(gx,gy))
    back=min(length*.65,.075)
    block=(intercept[0]+back*gx/length,intercept[1]+back*gy/length)
    keys={"meet":direction(intercept,origin),"block":direction(block,origin)}
    if side==1 and gaps[other]+.8<near and gaps[other]<14:
        keys["switch"]="w"
    if side==1 and near<3.7 and s["ball"][2]<.9 and me[0]<cx+.03:
        keys["challenge"]="t"
    if held_key(s) and near<5.5:keys["brake"]="x"
    keeper=xy(s["ours"][0]);role=s["ours_roles"][n]
    backs=[p[0] for i,p in field.items() if i!=n and s["ours_roles"][i] in (1,2,3)]
    goal_side=[p for i,p in field.items() if i!=n and p[0]<cx]
    guard=min((abs(y-cy*(1+x)/max(.035,1+cx))*METRES for x,y in goal_side),default=30)
    sign=1 if cy>=0 else -1
    facts=[depth,width,s["ball"][2],side==1,near,gaps[other],near-gaps[other],(me[0]-cx)*METRES,
           (me[1]-cy)*METRES*sign,vx*METRES,vy*METRES*sign,dx*METRES,dy*METRES*sign,
           (1+keeper[0])*METRES,keeper[1]*METRES*sign,guard,len(goal_side),
           (me[0]-median(backs))*METRES if backs else 0,role in (1,2,3),role in (4,5,6,7,8),
           "sprint" in s["sticky"],dist(field[other],intercept)*METRES,dist(me,intercept)*METRES,
           dist(me,block)*METRES]
    return facts,keys
