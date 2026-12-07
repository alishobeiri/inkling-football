"""Rank a short ground pass by the expected change in the score over ten seconds."""
from math import dist, hypot

from moving_offside import projection
from onside_passing import margin
from passing_target_comparison import probability, targets
from passing_targets import held_key
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import metres


def keeper_options(state):
    """The keeper uses the same directional controls, including their assisted targeting."""
    origin = metres(state["ball"])
    by_shirt = {}
    for aim, unit in UNIT.items():
        rank = ranked_receivers(state, aim, 6, 10)
        if not rank:
            continue
        _, shirt, _ = rank[0]
        point = metres(state["ours"][shirt])
        dx, dy = point[0]-origin[0], point[1]-origin[1]
        length = hypot(dx, dy)
        if not 4 <= length <= 35 or max(margin(state, shirt), projection(state, shirt, 5)) > -.4:
            continue
        alignment = (dx*unit[0] + dy*unit[1])/length
        if alignment >= .71 and (shirt not in by_shirt or alignment > by_shirt[shirt][0]):
            by_shirt[shirt] = (alignment, dict(shirt=shirt, aim=aim, length=length, progress=dx))
    return [option for _, option in by_shirt.values()]


def options(state):
    if state["mode"] != "normal" or state["possession"] != [0, state["active"]] or sum(state["theirs_active"]) < 2:
        return []
    return targets(state) if state["active"] else keeper_options(state)


def route_features(state, option):
    origin = metres(state["ball"])
    shirt, aim = option["shirt"], option["aim"]
    dest = projected(state, "ours", shirt, 6)
    dx, dy = dest[0]-origin[0], dest[1]-origin[1]
    length = max(.1, hypot(dx, dy))
    opponents = [j for j, on in enumerate(state["theirs_active"]) if on]
    def space(point, ticks):
        return min(dist(point, projected(state, "theirs", j, ticks)) for j in opponents)
    lane = min(space((origin[0]+dx*f, origin[1]+dy*f), min(10, 5+f*length/1.6))
               for f in (.2, .4, .6, .8, 1.))
    ux, uy = UNIT[aim]
    vx, vy = metres(state["ours_direction"][state["active"]])
    head = UNIT.get(held_key(state), (0, 0))
    room = space(dest, 8)
    # A receiver with a second outlet can play beyond their first touch.
    onward = []
    for n, active in enumerate(state["ours_active"]):
        if not active or n in (state["active"], shirt) or margin(state,n) > -.4:
            continue
        p = projected(state, "ours", n, 6)
        if p[0] >= dest[0]+2 and 4 <= dist(p, dest) <= 20:
            mid = ((p[0]+dest[0])/2, (p[1]+dest[1])/2)
            onward.append(min(space(mid, 8), space(p, 10)))
    return [origin[0], abs(origin[1]), dx, length, abs(dest[1]), space(origin, 3), lane, room,
            room-space(metres(state["ours"][shirt]), 0), max(onward, default=0),
            (ux*dx + uy*dy)/length, ux*head[0]+uy*head[1], ux*vx+uy*vy,
            float(shirt == 0), max(0, -origin[0]/54.4)*max(0, 4-lane)]


def conversion_features(x, lost, progressed):
    depth = x / 54.4
    return [depth, depth*depth, float(lost), float(progressed), depth*lost, depth*progressed,
            float(lost and progressed)]


def destination_features(state, option):
    x, y = metres(state["ball"])
    end_x, end_y = projected(state, "ours", option["shirt"], 6)
    length = max(.1, hypot(end_x-x, end_y-y))
    opponents = [n for n, active in enumerate(state["theirs_active"]) if active]
    headings = [UNIT[option["aim"]], ((end_x-x)/length, (end_y-y)/length)]
    exposure = 0.
    for ux, uy in headings:
        for f in (.25, .5, .75, 1.):
            along = f*min(18.,length)
            point = (x+along*ux, y+along*uy)
            ticks = min(10, 5+along/1.6)
            gap = min(dist(point, projected(state, "theirs", n, ticks)) for n in opponents)
            proximity = max(0, 1-dist(point, (-54.4,0))/42)
            exposure = max(exposure, proximity**2*max(0, 1-gap/6))
    return [end_x-x, dist((end_x,end_y),(54.4,0)), exposure]


def conversion_input(features, lost, progressed, route_aware):
    base = conversion_features(features[0], lost, progressed)
    if route_aware:
        dx, goal_distance, threat = features[-3:]
        base.extend([dx, goal_distance, threat, threat*lost, goal_distance*progressed])
    return base


def forecast(features, model):
    def estimate(name, vector):
        return probability(dict(vector=vector), model[name])
    loss = estimate("lose", features)
    attack = danger = progress = 0.
    for lost, weight in ((False, 1-loss), (True, loss)):
        advance = estimate("progress_lost" if lost else "progress_kept", features)
        progress += weight*advance
        for progressed, mass in ((False, weight*(1-advance)), (True, weight*advance)):
            context = conversion_input(features, lost, progressed, model.get("route_aware",False))
            gf = estimate("score", context)
            ga = (1-gf)*estimate("concede_if_no_goal_for", context)
            attack += mass*gf
            danger += mass*ga
    return dict(value=100*(attack-danger), score=attack, concede=danger, lose=loss, progress=progress)


def ranking(state, model):
    rows = []
    for o in options(state):
        features = route_features(state, o)
        if model.get("route_aware"):
            features.extend(destination_features(state, o))
        rows.append(dict(shirt=o["shirt"], aim=o["aim"], **forecast(features, model)))
    return sorted(rows, key=lambda r: (-r["value"], r["shirt"]))


def format_ranking(rows):
    return "\n".join(f"{rank}. #{r['shirt']}  outlet {r['value']:+.1f}  |  "
                      f"score {r['score']:.1%}  concede {r['concede']:.1%}  "
                      f"lose {r['lose']:.0%}  advance {r['progress']:.0%}  |  {r['aim']}=aim"
                      for rank, r in enumerate(rows, 1))


def decision_text(state, rows):
    from player_context import KEY_TO_ACTION
    held = held_key(state)
    heading = KEY_TO_ACTION[held].replace("_"," ") if held else "neutral"
    lines = [f"@ #{state['active']}. Held direction {heading}. Short ground outlets ranked by "
             "net goals per 100 attempts over 10 s. Lose = opponent controls or shoots. "
             "Advance = gain 10 m under control before loss or shot."]
    for i, row in enumerate(rows, 1):
        aim = row["aim"]
        action = "p=pass now" if aim == held else f"{aim}=aim {KEY_TO_ACTION[aim].replace('_',' ')}"
        lines.append(f"{i}. #{row['shirt']}  {row['value']:+.1f}  "
                     f"lose {row['lose']:.0%}  advance {row['progress']:.0%}  {action}")
    if state["active"] == 0 and held in ("6","3","9"):
        from keeper_passing_lanes import lane
        risk = lane(state,held)
        current = next((r for r in rows if r["aim"] == held),None)
        if current and risk["threat_gap"] <= 2.5:
            distance = dist(metres(state["ball"]), metres(state["ours"][current["shirt"]]))
            if risk["along"] <= distance+2:
                lines.append(f"On the current ground lane, opponent #{risk['shirt']} comes within an estimated "
                             f"{risk['threat_gap']:.0f} m, {risk['along']} m along the pass.")
    return "\n".join(lines)
