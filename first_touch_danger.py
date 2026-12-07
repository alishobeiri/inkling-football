"""Visible goal-side cover and the strength of a challenge at an own-half first touch."""
from math import dist, hypot

from shot_preparation import metres
from hard_first_touch import LABELS, situation
from defensive_switch import SWITCH_RULES
from sampling_protocol import MENU_SUFFIX

SYSTEM=("You control @, defending the left goal. On a contested ball, compare your current run "
        "with the other available action. Read how much cover remains if they get there first. "
        + SWITCH_RULES + " Choose one displayed button." + MENU_SUFFIX)


def features(s,f):
    bx,by=f["ball"]
    ours=[metres(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
          if on and i not in (0,s["active"])]
    keeper=metres(s["ours"][0])
    goal=(-54.4,0.)
    gx,gy=goal[0]-bx,-by
    length=max(1.,hypot(gx,gy));gx/=length;gy/=length
    between=[(abs((x-bx)*gy-(y-by)*gx),dist((x,y),f["ball"])) for x,y in ours
             if 0<(x-bx)*gx+(y-by)*gy<length]
    opponent=metres(s["theirs"][f["rival"]])
    oppvel=metres(s["theirs_direction"][f["rival"]])
    ballvel=metres(s["ball_direction"])
    x=f["x"]
    return [length, abs(by), bx+54.4, dist(keeper,goal), dist(keeper,f["ball"]),
            min((a for a,_ in between),default=30.),min((b for _,b in between),default=40.),
            sum(a<6 for a,_ in between),sum(a<12 for a,_ in between),
            min((dist(q,opponent) for q in ours),default=40.),
            f["gap"], f["miss"],x[3],x[4],x[5],x[6],x[10],x[11],
            oppvel[0]*gx+oppvel[1]*gy,ballvel[0]*gx+ballvel[1]*gy,
            f["velocity"][0]*gx+f["velocity"][1]*gy,x[16]]


def log_odds(vector, model):
    return model["bias"]+sum(w*max(-3,min(3,(v-m)/scale))
                            for w,v,m,scale in zip(model["weights"],vector,model["mean"],model["scale"],strict=True))


def choice(rows,i,key,cfg):
    if any(r.get("target_comparison",{}).get("first_touch_danger") or
           r.get("target_comparison",{}).get("hard_first_touch") for r in rows[max(0,i-12):i]):
        return
    f=situation(rows,i,key)
    if not f or f["phase"]!=cfg["phase"]:return
    assert cfg["kind"]=="stride"
    stride=f["opts"].get("stride")
    if not stride or stride==key:return
    s=rows[i]["state"];x=features(s,f)
    if log_odds(x,cfg["model"])<cfg["cut"]:return
    options=[f"{key}={LABELS[key].replace('_',' ')}",
             f"{stride}={LABELS[stride].replace('_',' ')} along your current run"]
    if (s["steps_left"]+s["active"])%2:options.reverse()
    count=int(x[7])
    if count==0:cover="No other outfielder protects the direct path to goal"
    elif count==1:cover="One other outfielder covers the direct path to goal"
    else:cover=f"{count} other outfielders cover the direct path to goal"
    text=(f"@ #{s['active']} is {x[13]:.1f} m from a loose ball in our half, moving "
          f"{LABELS[stride].replace('_',' ')} at {10*f['speed']:.1f} m/s. "
          f"Their #{f['rival']} is {f['gap']:.1f} m from the ball. "
          f"The ball is {x[0]:.0f} m from our goal. {cover}. " + " | ".join(options))
    return text,dict(first_touch_danger=f["phase"],original=key,move=stride,kind="stride")
