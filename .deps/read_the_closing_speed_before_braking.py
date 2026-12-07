"""Describe the observed closing run and the time occupied by the two available buttons."""
from math import dist, hypot

from brake_before_the_shot import SYSTEM as BRAKE_SYSTEM, offer
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import metres


GUIDE = (BRAKE_SYSTEM.removesuffix(BALANCED_SUFFIX)+
         " Estimate whether @ is catching the attacker, already running past, or losing ground. "
         "A sprint release uses this input and leaves the previous direction held. If you ease off, "
         "you may get another speed choice in 0.6 seconds. Protect the route to goal and judge "
         "whether the next touch can be reached at controlled speed."+BALANCED_SUFFIX)


def menu(rows,t,key):
    s=rows[t]["state"]
    text=offer(s,key)
    if text is None:
        return None
    n=s["active"]
    side,shirt=s["possession"]
    ball=metres(s["ball"])
    if side<0:
        shirt=min((dist(metres(p),ball),i) for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i])[1]
    runner=metres(s["theirs"][shirt])
    me=metres(s["ours"][n])
    motion=metres(s["ours_direction"][n])
    rival_motion=metres(s["theirs_direction"][shirt])
    offset=tuple(x-y for x,y in zip(me,runner))
    velocity=tuple(x-y for x,y in zip(motion,rival_motion))
    speed2=sum(v*v for v in velocity)
    ticks=min(6,max(0,-sum(x*v for x,v in zip(offset,velocity))/speed2)) if speed2>1e-6 else 0
    gap=hypot(*(x+ticks*v for x,v in zip(offset,velocity)))
    history=""
    if t>=3:
        recent=[r["state"] for r in rows[t-3:t+1]]
        if all(z["active"]==n and z["score"]==s["score"] and z["mode"]=="normal" and
               z["possession"] in ([-1,-1],[1,shirt]) for z in recent):
            start=recent[0]
            old=dist(metres(start["ours"][n]),metres(start["theirs"][shirt]))
            history=f' In the last 0.3 s their separation went from {old:.1f} to {dist(me,runner):.1f} m.'
    extra=(f'@ is moving at {10*hypot(*motion):.1f} m/s.{history} If both players maintain their current '
           f'velocities, their closest approach in the next 0.6 s is {gap:.1f} m at {ticks/10:.1f} s.')
    pos=text.index(key+"=")
    return text[:pos]+extra+" "+text[pos:]
