"""Estimate where a long free kick will first be controlled, including the roll after landing."""
from math import dist

from restart_flight import flight_features, parameters
from tactical_context import xy

M=54.4


def observed(rows,i,start,config):
    s=rows[i]["state"]
    (bx,by),dt,vec=flight_features(rows,i,start)
    coefficients=parameters(config["path"],config["sha256"])
    point=(bx+sum(a*b for a,b in zip(vec,coefficients[0])),by+sum(a*b for a,b in zip(vec,coefficients[1])))
    vx,vy=(v*M for v in xy(s["ball_direction"]))
    sign=1 if by>=0 else -1
    row=[(point[0]-bx),(point[1]-by)*sign,dt,dt*vx,dt*vy*sign,vx,vy*sign,bx,abs(by),i-start,
         s["ball"][2],s["ball_direction"][2]]
    for team in ("ours","theirs"):
        def candidate(n):
            x,y=(v*M for v in xy(s[team][n]))
            u,v=(w*M for w in xy(s[team+"_direction"][n]))
            predicted=(x+min(10,dt)*u,y+min(10,dt)*v)
            return dist(predicted,point),x-point[0],(y-point[1])*sign,u,v*sign
        candidates=sorted(candidate(n) for n,on in enumerate(s[team+"_active"]) if on)
        for c in candidates[:2]:row.extend(c)
    return row,point,sign

from math import hypot
from passing_targets import held_key
from phase_controls import keys_for, options
from restart_flight import launch
from sampling_protocol import MENU_SUFFIX,displayed_keys
from tactical_context import direction

SYSTEM=("We defend the left goal. Their long free kick can bounce or roll past its first landing spot. "
        "Read where the next player is likely to control it. If a forward can reach it, stay goal-side "
        "and cover the central route. Use one displayed button."+MENU_SUFFIX)


def predict(rows,i,start,fs,model):
    row,point,sign=observed(rows,i,start,fs["restart_flight"])
    values=[1.]+[max(-6,min(6,(v-m)/s)) for v,m,s in zip(row,model["mean"],model["scale"],strict=True)]
    dx,dy,ticks=(sum(v*r[c] for v,r in zip(values,model["coef"],strict=True)) for c in range(3))
    return (point[0]+dx,point[1]+dy*sign),max(1,min(38,ticks)),point


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if not n:return None
    start=launch(rows,i)
    if start is None:return None
    fs=game["features"].copy();cfg=fs.pop("restart_reception")
    point,eta,drop=predict(rows,i,start,fs,cfg["model"])
    px,py=point
    if not -51<px<-14 or abs(py)>25 or px>drop[0]-1.5:return None
    def forecast(team,k):
        x,y=xy(s[team][k]);u,v=xy(s[team+"_direction"][k])
        t=min(eta,7)
        return (M*(x+t*u),M*(y+t*v))
    rivals=[dist(forecast("theirs",k),point) for k,on in enumerate(s["theirs_active"]) if k and on]
    help_gaps=[dist(forecast("ours",k),point) for k,on in enumerate(s["ours_active"]) if k!=n and on]
    if not rivals or not help_gaps:return None
    me=xy(s["ours"][n]);u,v=xy(s["ours_direction"][n])
    gap=dist((me[0]*M,me[1]*M),point)
    if gap>min(21,5+.85*eta) or min(rivals)>min(18,6+.8*eta) or min(help_gaps)+3<gap:return None
    # Cover the line from the likely first touch to our goal rather than overshooting the bouncing ball.
    depth=2.8 if cfg["mode"]=="cover" else 0
    length=max(1,hypot(M+px,py))
    aim=(px-depth*(M+px)/length,py-depth*py/length)
    head=held_key(s)
    step=direction((aim[0]/M,aim[1]/M),(me[0]+2*u,me[1]+2*v))
    if dist((me[0]*M,me[1]*M),aim)<1.3:
        key="x" if head else "5"
    else:
        key=step if step!=head else ("r" if gap>4 and "sprint" not in s["sticky"] else "5")
    normal=messages_at(dict(game,features=fs),i)[-1]["content"]
    controls=keys_for(*options(fs));choices=displayed_keys(normal,controls)
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(choices))
    if usual==key or key=="5" and (usual==head or usual=="r" and "sprint" in s["sticky"]):return None
    label=("hold this spot" if key=="x" else "continue on this line" if key=="5" else controls[key].replace("_"," "))
    read="cover the goal side of their first touch" if depth else "meet the ball where it can be controlled"
    text=(f"The free kick should carry {round(drop[0]-px)} m beyond the drop before a player controls it. "
          f"{usual}={choices[usual].replace('_',' ')} | {key}={label} to {read}")
    return text,usual,(usual,key)


def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["restart_reception"]["system"]),dict(role="user",content=cue[0])]
