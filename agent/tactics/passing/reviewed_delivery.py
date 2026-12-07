"""Finish the support pass chosen after an offside warning, while the named runner is still legal."""
from math import dist,hypot
import re
from moving_offside import projection
from onside_passing import POWER, margin
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import lane_gap,xy

def checked_route(game,start):
    from pass_review import warning_for_choice
    row=game["decisions"][start]
    chosen=row.get("reply")
    if chosen not in ("p","1","2","3","4","6","7","8","9") or row.get("proposed_reply") not in POWER or row["proposed_reply"]==chosen:return None
    cue=warning_for_choice(game,start)
    if not cue:return None
    match=re.search(r"\b"+chosen+r"=(?:turn toward|short pass toward) supporting #(\d+)",cue[0])
    if match:return (held_key(row["state"]) if chosen=="p" else chosen),int(match[1])

def route_is_open(rows,i,aim,who):
    s=rows[i]["state"];n=s["active"]
    if (s["possession"]!=[0,n] or held_key(s)!=aim or not s["ours_active"][who]
            or max(margin(s,who),projection(s,who,3),projection(s,who,6))>-.8):return False
    pitch=receivers(s,rows[i-1]["state"])
    target,x,y=receiver_on_heading(*pitch,aim,POWER["p"])
    if target!=who or dist(pitch[:2],(x,y))*54.4>27:return False
    opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    return min(dist((x,y),p) for p in opponents)*54.4>=3 and lane_gap(pitch[:2],(x,y),opponents)*54.4>=2

def continuation(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if (not n or not i or s["mode"]!="normal" or s["possession"] not in ([0,n],[-1,-1])
            or dist(xy(s["ours"][n]),xy(s["ball"]))*54.4>4):return None
    for j in range(i-1,max(-1,i-16),-1):
        r=rows[j];z=r["state"];after=rows[j+1]["state"]
        if z["active"]!=n or z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"] not in ([0,n],[-1,-1]):break
        speed=xy(after["ball_direction"])
        if after["possession"][0]==-1 and hypot(*speed)*54.4>.85 and dist(speed,xy(z["ball_direction"]))*54.4>.5:break
        plan=checked_route(game,j)
        if not plan:continue
        aim,who=plan
        if not aim or not s["ours_active"][who]:return None
        if r["reply"]!="p":
            if j+1==i:
                if not route_is_open(rows,i,aim,who):return None
                return (f"You turned toward #{who}. They remain onside through the expected kick and the lane is open. "
                        f"p=play the short ground pass to #{who} now | 5=carry on",("p","5"))
            if rows[j+1].get("reply")!="p" or not route_is_open(rows,j+1,aim,who):return None
        if max(margin(s,who),projection(s,who,2))>0:return None
        return (f"The short pass to #{who} is queued. They are still onside. "
                f"{aim}=keep aiming at #{who} until contact | 5=leave the controls as they are",(aim,"5"))
    return None
