"""Expose cross prevention, reachable pass interceptions, and tackle timing from visible player positions."""
from math import hypot
from tactical_context import direction,xy
from set_piece_context import report as set_piece_report


def report(state, previous, features):
    text=set_piece_report(state,features)
    cfg=features["defending"]
    team,holder=state["possession"]
    if team==0 or state["active"]==0 or not (text.startswith("Defending") or text.startswith("Loose ball")):
        return text
    me=xy(state["ours"][state["active"]]);ball=xy(state["ball"])
    gap=hypot(ball[0]-me[0],ball[1]-me[1])
    body=text.split(". ",1)[-1]
    opts=[(k,l) for item in body.split(" | ") if "=" in item for k,labels in [item.split("=",1)] for l in labels.split(" and ")]
    description=text.split(". ",1)[0]
    if cfg.get("timed_tackle") and team==1 and previous and previous["active"]==state["active"] and previous["possession"]==state["possession"]:
        old_me=xy(previous["ours"][state["active"]]);old_ball=xy(previous["ball"]); opp=xy(state["theirs"][holder])
        close_before=hypot(old_me[0]-old_ball[0],old_me[1]-old_ball[1])<.045
        now_close=gap<.048 and hypot(opp[0]-me[0],opp[1]-me[1])<.052
        if close_before and now_close and me[0]<ball[0]+.014 and (ball[0]>-.65 or gap<.027):
            return ("Their carrier has stayed within tackling reach for two observations. "
                    f"t=timed tackle on the ball | {direction(ball,me)}=close without tackling")
        opts=[(k,l) for k,l in opts if k!="t"]
    if cfg.get("cross_cover") and ball[0]<-.46 and abs(ball[1])>.18 and gap>.085:
        opp=[xy(p) for i,p in enumerate(state["theirs"]) if i!=0 and i!=holder and state["theirs_active"][i]]
        candidates=[p for p in opp if p[0]<ball[0]+.06 and abs(p[1])<abs(ball[1])-.03]
        if candidates:
            receiver=min(candidates,key=lambda p:hypot(p[0]+.96,p[1]))
            cut=direction((max(-.97,receiver[0]-.035),receiver[1]+(.035 if ball[1]>receiver[1] else -.035)),me)
            # The nearest player can still close down the wide carrier if a teammate has cover.
            ours=[xy(p) for i,p in enumerate(state["ours"]) if i not in (0,state["active"]) and state["ours_active"][i]]
            marked=min((hypot(x-receiver[0],y-receiver[1]) for x,y in ours),default=2)<.075
            if not marked:
                description="Unmarked central runner awaits a cross near our goal"
                opts.insert(0,(cut,"mark receiver and cut out the cross"))
    if cfg.get("incoming") and team==-1 and abs(state["ball_direction"][0])>.012 and ball[0]<.35:
        vx,vy=xy(state["ball_direction"])
        opp=[xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]]
        for dt in range(2,26,2):
            lead=(1-.974**dt)/.026
            land=max(-.98,min(.98,ball[0]+vx*lead)),max(-.63,min(.63,ball[1]+vy*lead))
            target=min(opp,key=lambda a:hypot(a[0]-land[0],a[1]-land[1]))
            their_gap=hypot(target[0]-land[0],target[1]-land[1])
            if their_gap>dt*.011:continue
            if hypot(me[0]-land[0],me[1]-land[1])>their_gap+.055:
                cut=direction((max(-.97,land[0]-.07),land[1]*.9),me)
                desc="Their runner can meet this pass first"
                opts.insert(0,(cut,"recover goal-side of the receiver"))
                description=desc
            break
    grouped={}
    for k,label in opts:
        if label not in grouped.setdefault(k,[]):grouped[k].append(label)
    return description+". "+" | ".join(f"{k}={' and '.join(v)}" for k,v in grouped.items())
