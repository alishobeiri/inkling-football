"""Before a redirected short pass, let the passer finish turning when the opponent leaves time."""
from math import dist,hypot
from moving_offside import projection
from onside_passing import margin
from reviewed_delivery import checked_route,route_is_open
from tactical_context import xy

def facing(s,who):
    n=s["active"]
    mx,my=xy(s["ours"][n]);x,y=xy(s["ours"][who]);u,v=xy(s["ours_direction"][n])
    speed=hypot(u,v)
    return speed*54.4<.12 or ((x-mx)*u+(y-my)*v)>=.7*speed*hypot(x-mx,y-my)

def continuation(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if (not n or not i or s["mode"]!="normal" or s["possession"] not in ([0,n],[-1,-1])
            or dist(xy(s["ours"][n]),xy(s["ball"]))*54.4>4):return None
    for j in range(i-1,max(-1,i-18),-1):
        r=rows[j];z=r["state"];after=rows[j+1]["state"]
        if z["active"]!=n or z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"] not in ([0,n],[-1,-1]):break
        speed=xy(after["ball_direction"])
        if after["possession"][0]==-1 and hypot(*speed)*54.4>.85 and dist(speed,xy(z["ball_direction"]))*54.4>.5:break
        plan=checked_route(game,j)
        if not plan:continue
        aim,who=plan
        if not aim or not s["ours_active"][who]:return None
        later=[q.get("reply") for q in rows[j+1:i]]
        kicked=r["reply"]=="p" or "p" in later
        if kicked:
            if any(k in ("h","s","l") for k in later) or max(margin(s,who),projection(s,who,2))>0:return None
            return (f"The short pass to #{who} is queued. They are still onside. "
                    f"{aim}=keep aiming at #{who} until contact | 5=leave the controls as they are",(aim,"5"))
        if i-j>5 or any(k not in (aim,"5") for k in later) or not route_is_open(rows,i,aim,who):return None
        me=xy(s["ours"][n])
        closest=min(dist(me,xy(p)) for p,a in zip(s["theirs"],s["theirs_active"]) if a)*54.4
        if facing(s,who) or closest<2.8:
            return (f"You turned toward #{who}. They remain onside through the expected kick and the lane is open. "
                    f"p=play the short ground pass to #{who} now | 5=carry on",("p","5"))
        if i-j>=5:return None
        return (f"You picked onside support #{who}. Your body is still moving across the passing lane. "
                f"{aim}=finish turning toward #{who} | 5=continue the turn",(aim,"5"))
    return None
