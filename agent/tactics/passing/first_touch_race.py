"""Compare the distance each side must cover to a moving ball before planning the first touch."""
from math import dist
from regain_first_heading import cue
from short_pass_projection import projected
from shot_preparation import metres


def distances(s):
    ball=metres(s["ball"]);velocity=metres(s["ball_direction"])
    target=(ball[0]+2*velocity[0],ball[1]+2*velocity[1])
    ours=dist(target,projected(s,"ours",s["active"],2))
    rival,shirt=min((dist(target,projected(s,"theirs",j,2)),j) for j,on in enumerate(s["theirs_active"]) if on)
    return ours,rival,shirt


def offer(rows,i,key,mode):
    # Keep all original football controls available when the opponent has the shorter route.
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["ball"][0]>=0 or s["possession"][0]==1 or not any(s["theirs_active"]):
        return
    ours,rival,n=distances(s)
    if ours>=rival:return
    event=cue(rows,i,key,mode)
    if not event:return
    text,tag=event
    if tag["arrival"]=="start":
        text=(f"In 0.2 s @ projects {ours:.1f} m from the moving ball and their #{n} {rival:.1f} m. "+text)
    return text,tag
