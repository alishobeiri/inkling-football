"""Show who is pressing and which onside opponent is free between the ball and our goal."""
from math import hypot
from tactical_context import direction,xy,lane_gap
from set_piece_context import report as base_report


def report(state,features):
    text=base_report(state,features);cfg=features["marking"];n=state["active"]
    t,h=state["possession"]
    if t!=1 or n==0 or state["mode"]!="normal":return text
    ball=xy(state["ball"]);me=xy(state["ours"][n])
    if ball[0]>cfg.get("line",.05):return text
    others=[xy(p) for i,p in enumerate(state["ours"]) if i!=n and state["ours_active"][i]]
    all_ours=[xy(p) for i,p in enumerate(state["ours"]) if state["ours_active"][i]]
    their=[(i,xy(p)) for i,p in enumerate(state["theirs"]) if i not in (0,h) and state["theirs_active"][i]]
    if not others or not their:return text
    second=sorted(p[0] for p in all_ours)[1]
    my_gap=hypot(ball[0]-me[0],ball[1]-me[1])
    helper=min(hypot(x-ball[0],y-ball[1]) for x,y in others)
    guarded=helper<.075 and helper<my_gap+.012
    threats=[]
    for i,(x,y) in their:
        if x<min(0,ball[0],second)-.005 or x>ball[0]+.08 or abs(y)>.37:continue
        length=hypot(x-ball[0],y-ball[1])
        if not .07<length<.63:continue
        mark=min(hypot(x-ox,y-oy) for ox,oy in others)
        if mark<.075:continue
        space=lane_gap(ball,(x,y),others)
        if space<.025:continue
        goal=hypot(1+x,y)
        # Prefer the unmarked player who can make the most dangerous next touch.
        danger=-goal+.65*min(.25,mark)+.5*min(.16,space)-.15*length
        threats.append((danger,i,x,y))
    if not threats:return text
    _,i,x,y=max(threats)
    if not guarded and not (my_gap>.155 and ball[0]<-.52 and cfg.get("deep_cover")):return text
    vx,vy=xy(state["theirs_direction"][i])
    to_goal=(-1-x,-y);dist=max(.02,hypot(*to_goal))
    mark=(max(-.975,x+5*vx+.045*to_goal[0]/dist),y+5*vy+.045*to_goal[1]/dist)
    cover=direction(mark,me)
    chase=direction(ball,me)
    if cover==chase:return text
    if guarded:
        return (f"A teammate is already pressing their carrier; an onside runner is unmarked. "
                f"{cover}=cover the runner goal-side | {chase}=double-team their carrier")
    return (f"A cross can reach their unmarked runner before @ reaches the carrier. "
            f"{cover}=cover the runner goal-side | {chase}=continue toward the wide carrier")
