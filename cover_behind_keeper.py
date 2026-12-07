"""Recover behind the goalkeeper when he leaves the goal to engage an attacker."""
from math import dist

from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM=("You control @, the outfield defender. Our goal is left. When our goalkeeper comes out "
        "to confront the carrier, decide who should challenge and who should cover the goal behind him. "
        "Choose one displayed button. "+DELIBERATION+MENU_SUFFIX)
LABELS=keys_for(True,True,True)
GOAL=-54.4


def situation(s):
    side,carrier=s["possession"]
    n=s["active"]
    if s["mode"]!="normal" or side!=1 or not n or s["ball"][2]>1.8:
        return
    x,y=metres(s["ball"])
    if x> -25 or abs(y)>23:
        return
    kx,ky=metres(s["ours"][0])
    if kx-GOAL<5.5 or kx>x+2.5:
        return
    near=dist((kx,ky),(x,y))
    if near>13:
        return
    me=metres(s["ours"][n])
    gap=dist(me,(x,y))
    if gap<3 or gap+.5<near or dist(me,(GOAL,0))>30:
        return
    # Which side of the goal is angularly farther from the keeper, as seen by the carrier?
    # Saturate the projection when keeper and striker are almost level.
    yline=y+(ky-y)*(x-GOAL)/max(1.,x-kx)
    post=-2.6 if yline>0 else 2.6
    if abs(yline)<.5:
        post=-2.6 if y>=0 else 2.6
    if any(dist(metres(pos),(GOAL+2,post))<3.3 for j,(pos,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,n)):
        return
    return dict(n=n,carrier=carrier,x=x,y=y,kx=kx,near=near,gap=gap,post=post)


def choice(rows,i,key,mode):
    s=rows[i]["state"]
    if not (f:=situation(s)):
        return
    n=f["n"]
    old=None
    for j in range(i-1,max(-1,i-20),-1):
        row=rows[j];z=row["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"] or z["active"]!=n or z["possession"]!=s["possession"]:
            break
        tag=row.get("target_comparison",{})
        if tag.get("keeper_cover")=="start":
            if row["reply"]!=tag["move"] or i-j>8:
                return
            old=j
            break
    depth=1.8 if mode=="post" else max(2.5,min(7.5,(f["kx"]-GOAL)*.7))
    frac=min(1.,depth/max(.2,f["x"]-GOAL))
    target=(GOAL+depth,f["post"]+frac*(f["y"]-f["post"]))
    me=projected(s,"ours",n,2)
    head=direction((target[0]/54.4,target[1]/54.4),(me[0]/54.4,me[1]/54.4))
    held=held_key(s)
    gap=dist(me,target)
    if gap<1.2:
        move="x" if held else "5"
    elif head==held:
        move="r" if gap>4.5 and "sprint" not in s["sticky"] else "5"
    else:
        move=head
    if key==move or (move=="5" and key==held):
        return
    where="the exposed side of the goal line" if mode=="post" else "the exposed shot lane behind the keeper"
    text=(f"Their #{f['carrier']} controls the ball. Our goalkeeper is {f['kx']-GOAL:.0f} m off the line, "
          f"{f['near']:.0f} m from the carrier. @ #{n} is {f['gap']:.0f} m from the carrier, "
          f"{gap:.0f} m from cover behind the keeper. ")
    name="hold position" if move=="x" else "keep moving" if move=="5" and held else LABELS[move].replace("_"," ")
    labels=(f"{move}={name} to cover {where}",f"{key}={LABELS[key].replace('_',' ')}")
    if (s["steps_left"]+n)%2:
        labels=labels[::-1]
    tag=dict(keeper_cover="start" if old is None else "follow",move=move,original=key,carrier=f["carrier"])
    return text+" | ".join(labels),tag
