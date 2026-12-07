"""Locate a playable loose rebound after the ball changes direction beside our goalkeeper."""
from math import dist
from running_ball import ball_at
from sampling_protocol import MENU_SUFFIX
from tactical_context import xy,direction

M=54.4
SYSTEM=("We defend the left goal. A loose rebound can be shot immediately. When a teammate is "
        "better placed, request a switch and read which shirt is selected. If @ can arrive first, "
        "attack the rebound or clear it away from our goal. Choose one displayed button."+MENU_SUFFIX)

def rebound_tick(rows,i):
    s=rows[i]["state"]
    if not s["active"] or s["mode"]!="normal" or s["possession"][0]!=-1 or s["ball"][0]>-.59:return None
    for j in range(i,max(0,i-3),-1):
        z=rows[j]["state"];old=rows[j-1]["state"]
        if any(p["mode"]!="normal" or p["score"]!=s["score"] for p in (z,old)):break
        if z["possession"][0]!=-1:break
        vel=xy(z["ball_direction"]);incoming=xy(old["ball_direction"])
        if (incoming[0]*M>-.8 or vel[0]*M<.35 or dist(vel,incoming)*M<1.5):continue
        if min(dist(xy(p["ball"]),xy(p["ours"][0]))*M for p in (z,old))<=2.4:return j
    return None

def geometry(s):
    me=s["active"]
    for t in (1,2,3,4):
        if s["ball"][2]+t*s["ball_direction"][2]-.04*t*t>2.4:continue
        point=ball_at(s,t)
        def distances(team):
            result={}
            for n,(p,v,on) in enumerate(zip(s[team],s[team+"_direction"],s[team+"_active"])):
                if not n or not on:continue
                x,y=xy(p);u,w=xy(v)
                result[n]=M*dist((x+t*u,y+t*w),point)
            return result
        ours=distances("ours");theirs=distances("theirs")
        if not ours or not theirs:continue
        n=min(ours,key=ours.get);r=min(theirs,key=theirs.get)
        if ours[n]>2.2+.18*t or theirs[r]>4 or ours[n]>theirs[r]+1.5:continue
        x,y=xy(s["ours"][me]);u,v=xy(s["ours_direction"][me])
        aim=direction(point,(x+u,y+v))
        return dict(best=n,rival=r,aim=aim,ticks=t,ours=round(ours[n],1),active_gap=round(ours[me],1))
    return None

def menu(rows,i,k,controls):
    j=rebound_tick(rows,i)
    if j is None:return None
    s=rows[i]["state"];me=s["active"];f=geometry(s)
    if not f:return None
    labels={};n=f["best"];aim=f["aim"]
    if n!=me and f["active_gap"]>=f["ours"]+2:
        labels["w"]=f"request a switch, #{n} is closer to the rebound"
    elif me==n or f["active_gap"]<=3.1:
        if aim!="5":labels[aim]="move to the projected rebound"
        labels["s"]="try to clear the rebound on the first touch"
    labels.setdefault(k,controls[k].replace("_"," "))
    if len(labels)<2:return None
    return dict(**f,release=j,key=k,active=me,options=list(labels),
        text=f"Ball coming back out near our goalkeeper. Their #{f['rival']} is arriving. @ is #{me}. "+
        " | ".join(f"{b}={v}" for b,v in labels.items()))
