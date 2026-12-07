"""Let a legal teammate play a moving ball when the controlled runner was offside at the kick."""
from math import dist, hypot
from moving_offside import projection
from onside_passing import POWER, margin
from running_ball import ball_at
from sampling_protocol import MENU_SUFFIX
from tactical_context import direction, xy

SYSTEM=("We attack right. Offside is set when a teammate plays the ball. If you were offside at that touch, "
        "running back cannot make you eligible for this pass. Let a nearby onside teammate take the ball "
        "when they can reach it. Choose one displayed button."+MENU_SUFFIX)
METRES=54.4


def opportunity(rows,i):
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"][0]!=-1 or s["ball"][0]<.015:
        return None
    j=i
    while j>max(0,i-28) and rows[j-1]["state"]["possession"][0]==-1:
        before=rows[j-1]["state"];after=rows[j]["state"]
        if before["mode"]!="normal" or before["score"]!=s["score"]:return None
        if dist(xy(before["ball_direction"]),xy(after["ball_direction"]))*METRES>.55:return None
        j-=1
    if not j:return None
    kick=rows[j-1]["state"];side,passer=kick["possession"]
    if side!=0 or passer==n or kick["mode"]!="normal" or kick["score"]!=s["score"] or sum(kick["theirs_active"])<2:return None
    v=xy(rows[j]["state"]["ball_direction"])
    if hypot(*v)*METRES<.65 or dist(v,xy(kick["ball_direction"]))*METRES<.36:return None
    if min(margin(kick,n),projection(kick,n,1))<=.35:return None
    requested=False
    for r in reversed(rows[max(0,j-18):j]):
        z=r["state"]
        if z["score"]!=s["score"] or z["active"]!=passer or z["mode"]!="normal" or z["possession"] not in ([0,passer],[-1,-1]):break
        if r.get("reply")=="s":return None
        if r.get("reply") in POWER:requested=True;break
    if not requested:return None
    eligible=[k for k,on in enumerate(s["ours_active"]) if on and k not in (passer,n) and max(margin(kick,k),projection(kick,k,1))<-.35]
    if not eligible:return None
    def where(team,num,t):
        p=xy(s[team][num]);u=xy(s[team+"_direction"][num])
        return (p[0]+t*u[0],p[1]+t*u[1])
    def gaps(t):
        point=ball_at(s,t)
        f=min((dist(where("ours",k,min(t,6)),point)*METRES,k) for k in eligible)
        rival=min(dist(where("theirs",k,min(t,6)),point)*METRES for k,on in enumerate(s["theirs_active"]) if on)
        return f,rival
    # Only intervene if the current runner is moving into the path of a playable ball.
    playable=[]
    for t in range(1,13):
        if s["ball"][2]+t*s["ball_direction"][2]-.049*t*t>1.8:continue
        point=ball_at(s,t)
        gap=dist(where("ours",n,min(6,t)),point)*METRES
        if gap<=1.7+.32*t:playable.append((gap,t,point))
    if not playable:return None
    _,t,point=min(playable)
    options=[]
    for extra in (0,3,6):
        (gap,shirt),rival=gaps(t+extra)
        if gap<=9 and gap<=rival+1.0:options.append((gap-rival,gap,shirt))
    if not options:return None
    _,_,shirt=min(options)
    # Step away across the ball's path, toward the side the runner already occupies.
    bx,by=xy(s["ball"]);vx,vy=xy(s["ball_direction"]);x,y=xy(s["ours"][n])
    sign=1 if (x-bx)*(-vy)+(y-by)*vx>=0 else -1
    dx,dy=-vy*sign,vx*sign
    key=direction((x+dx,y+dy),(x,y))
    if key=="5":return None
    return j,n,shirt,key


def briefing(game,i):
    hit=opportunity(game["decisions"],i)
    if hit is None:return None
    _,n,shirt,key=hit
    return (f"You control #{n}, beyond the line when this ball was played. #{shirt} was onside and can challenge for it. "
            f"{key}=step aside and leave the ball for #{shirt} | 5=continue on the current heading","5",(key,"5"))

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=SYSTEM),dict(role="user",content=cue[0])]
