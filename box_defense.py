"""Describe the carrier, the open shot line and the first reachable interception point."""
from math import hypot

from passing_targets import held_key
from tactical_context import direction, xy


def messages(game, index):
    cfg = game["features"]["box_defense"]
    rows = game["decisions"]
    s = rows[index]["state"]
    side, owner = s["possession"]
    n = s["active"]
    bx, by = xy(s["ball"])
    mx, my = xy(s["ours"][n])
    if cfg["mode"] == "handoff" and "team_pressure" in s["sticky"]:
        recent = [r for r in rows[max(0,index-12):index] if r["reply"]=="b" and r["state"]["score"]==s["score"]]
        if side==0 or s["mode"]!="normal" or not recent or rows[index]["frame"]-recent[-1]["frame"]>=12:
            return briefing(cfg, "Teammate press has run its course. B=release teammate to shape | 5=continue the press")
    if s["mode"]!="normal" or n==0 or side==0 or bx>cfg["start_x"]:
        return None
    if side==-1 and (cfg["mode"]=="handoff" or (s["ball_direction"][0]>=0 and bx>-.72)):
        return None
    vx,vy = xy(s["theirs_direction"][owner] if side==1 else s["ball_direction"])
    near = hypot(mx-bx,my-by)
    friends = [xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and i not in (0,n)]
    if not friends:
        return None
    candidate = min(friends,key=lambda p:hypot(p[0]-bx,p[1]-by))
    cover = any(x<bx and abs(y-by*(x+1)/max(.02,bx+1))<.12 for x,y in friends)
    # Predict the first place @ can reach as the ball or ball carrier advances.
    # Account for @'s momentum as well as the time needed to turn into the route.
    ux,uy = xy(s["ours_direction"][n])
    for ticks in range(2,19,2):
        lead = (1-.96**ticks)/.04 if side==-1 else min(ticks,8)
        tx = max(-.99,min(.99,bx+vx*lead))
        ty = max(-.62,min(.62,by+vy*lead))
        if hypot(tx-mx-ux*2,ty-my-uy*2) <= ticks*.013+.018:
            break
    meet = direction((tx,ty),(mx+ux*2,my+uy*2))
    # The keeper's position determines which side of the goal is least covered.
    _,ky = xy(s["ours"][0])
    post = (-.060 if ky>0 else .060)
    depth = min(.75,max(.17,(bx-mx+.04)/max(.045,1+bx)))
    screen = direction((bx-depth*(1+bx),by+depth*(post-by)),(mx+ux*2,my+uy*2))
    if cfg["mode"]=="handoff":
        if "team_pressure" in s["sticky"] or any(r["reply"] in ("w","b") for r in rows[max(0,index-90):index]
                                                  if r["state"]["score"]==s["score"]):
            return None
        if mx-bx<=cfg["beaten"]:
            return briefing(cfg, f"@ is goal-side of their carrier. A teammate is {'nearer' if hypot(candidate[0]-bx,candidate[1]-by)<near else 'farther from the ball'}. "
                            f"b=call teammate to press while @ covers | {screen}=screen the far post without calling for help")
        if near<=cfg["distance"]:
            return briefing(cfg,f"The carrier has edged past @ within four metres. "
                            f"w=switch defender | {meet}=try to reach the next touch with @")
        return None
    options = {}
    for k,meaning in ((meet,"meet the next touch"),(screen,"cover the open shot line")):
        options.setdefault(k,[]).append(meaning)
    if near>.10 and "sprint" not in s["sticky"] and held_key(s) in (screen,meet):
        options["r"]=["accelerate along the held route"]
    if "sprint" in s["sticky"] and near<.05:
        options["R"]=["slow down for contact"]
    phase = "Their carrier" if side==1 else "A loose ball"
    who = "goal-side" if mx<bx else "chasing from behind"
    text = (f"{phase} {'wide' if abs(by)>.22 else 'central'} in our defensive third. @ is {who}, "
            f"{'within a step' if ticks<=4 else 'several steps from the intercept'}. "
            f"{'A second defender covers goal' if cover else 'No second defender covers goal'}. ")
    return briefing(cfg, text+" | ".join(f"{k}={' and '.join(v)}" for k,v in sorted(options.items())))


def briefing(cfg, text):
    return [{"role":"system","content":cfg["system"]},{"role":"user","content":text}]
