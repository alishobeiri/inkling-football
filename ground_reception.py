"""Read a contested low ball before our defender has taken a first touch."""
from math import hypot
from passing_targets import receiver_on_heading
from tactical_context import KEYS, lane_gap, xy


def situation(s, prior):
    n = s["active"]
    if (prior is None or n == 0 or s["mode"] != "normal" or prior["mode"] != "normal"
            or prior["score"] != s["score"] or s["possession"][0] != -1
            or s["ball"][0] > -.38 or s["ball"][2] > 1.4):
        return None
    bx, by = xy(s["ball"])
    mx, my = xy(s["ours"][n])
    gap = hypot(mx-bx, my-by)
    old_x, old_y = xy(prior["ours"][n])
    old_bx, old_by = xy(prior["ball"])
    closing = hypot(old_x-old_bx, old_y-old_by) - gap
    if not .013 < gap < .132 or closing <= 0:
        return None
    rivals = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    pressure = min(hypot(x-bx, y-by) for x,y in rivals)
    if pressure > .14:
        return None
    targets = []
    for i, on in enumerate(s["ours_active"]):
        if i != n and on:
            x, y = xy(s["ours"][i]); vx, vy = xy(s["ours_direction"][i])
            targets.append((i,x+4*vx,y+4*vy))
    # The short outlet must be reachable by the game's directional pass selection.
    best = None
    for key in KEYS:
        receiver, x, y = receiver_on_heading(bx,by,targets,key,.16)
        distance = hypot(x-bx, y-by)
        if not receiver or not .055 < distance < .45 or x < bx-.05:
            continue
        room = min(.23, min(hypot(x-rx,y-ry) for rx,ry in rivals))
        lane = min(.22, lane_gap((bx,by),(x,y),rivals))
        value = min(room, lane) + .30*(x-bx) - .13*distance
        if best is None or value > best[0]:
            best = (value, key, receiver, room, lane)
    wide = "9" if by < 0 else "3"
    facts = dict(ball_x=bx, width=abs(by), ball_height=s["ball"][2],gap=gap*54.4,
                 marker_gap=pressure*54.4, closing=closing*54.4, goal_side=mx<bx,
                 sprint="sprint" in s["sticky"],outlet_lane=best[4]*54.4 if best else 0)
    return dict(facts=facts, wide=wide, short_aim=best[1] if best else wide,
                receiver=best[2] if best else None)
