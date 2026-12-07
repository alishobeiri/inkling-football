"""Optional chance creation and ball retention cues layered on the established passing policy."""
from math import hypot
from tactical_context import direction, lane_gap, xy
from match_context import report as base_report


def report(state, features):
    text = base_report(state,features)
    settings=features["attack"]
    who=state["active"]
    if state["possession"] != [0,who] or not text.startswith("On ball"):
        return text
    desc,raw=text.split(". ",1)
    opts = [(k,lab) for entry in raw.split(" | ") for k,labels in [entry.split("=",1)] for lab in labels.split(" and ")]
    me=xy(state["ours"][who])
    opponents=[xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]]
    pressure=min((hypot(x-me[0],y-me[1]) for x,y in opponents),default=2)
    if settings.get("patient"):
        opts=[(k,lab) for k,lab in opts if lab!="attempt a long shot"]
    if settings.get("shoot_central"):
        # Wait for a nearer or less acute shot, while keeping the ability to finish past an advanced keeper.
        kx,ky=xy(state["theirs"][0])
        if abs(me[1]) > .15 and me[0]<.90 and kx>.77:
            opts=[(k,lab) for k,lab in opts if lab!="shoot at goal"]
            desc=desc.replace("in shooting range","outside shooting range")
    if settings.get("through_space") and me[0]>-.15 and me[0]<.89:
        # Straight and diagonal drives are options even when a static passing lane looks attractive.
        target=(.95, max(-.12,min(.12,me[1]*.37)))
        run=direction(target,me)
        opening=lane_gap(me, (me[0]+.14,me[1]),opponents)
        if opening>.05 and pressure>.04:
            opts=[(run if lab=="carry through open lane" else k,lab) for k,lab in opts]
    if settings.get("attacking_third") and me[0]>.44:
        # Only describe a forward receiver as an attacking option when the receiver can advance the ball.
        eligible=[]
        for i,p in enumerate(state["ours"]):
            if i in (0,who) or not state["ours_active"][i]:continue
            x,y=xy(p)
            if x>me[0]+.09 and abs(y)<.36 and .07<hypot(x-me[0],y-me[1])<.55:
                eligible.append(direction((x,y),me))
        opts=[(k,lab) for k,lab in opts if "supporting receiver" not in lab and
              ("face open forward receiver" not in lab or k in eligible)]
    if settings.get("safe_outlet") and ((state["score"][0]>state["score"][1] and state["steps_left"]<1500)
                                       or me[0]<-.35) and pressure<.12:
        their_line=sorted((x for x,y in opponents),reverse=True)
        offside=max(0,state["ball"][0],their_line[1] if len(their_line)>1 else 1)
        receivers=[]
        for i,p in enumerate(state["ours"]):
            if i in (0,who) or not state["ours_active"][i]: continue
            x,y=xy(p)
            dx=x-me[0]
            length=hypot(dx,y-me[1])
            if not .09<length<.38 or x>offside+.001 or dx<-.18: continue
            room=min((hypot(x-xo,y-yo) for xo,yo in opponents),default=2)
            space=lane_gap(me,(x,y),opponents)
            if room>.085 and space>.05:
                receivers.append((.65*min(.2,space)+.6*min(.23,room)+.3*dx-.15*length,direction((x,y),me)))
        if receivers:
            from player_context import KEY_TO_ACTION
            _,aim=max(receivers)
            if KEY_TO_ACTION[aim] in state["sticky"]:
                opts.insert(0,("p","pass now to open supporting receiver"))
            else:
                opts.insert(0,(aim,"face open supporting receiver"))
    grouped={}
    for key,label in opts:
        if label not in grouped.setdefault(key,[]):grouped[key].append(label)
    return desc+". "+" | ".join(f"{k}={' and '.join(v)}" for k,v in grouped.items())
