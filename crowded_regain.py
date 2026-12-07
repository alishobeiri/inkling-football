"""Read a defender's approach to a possible crowded regain from the current game observation."""
from math import dist, exp, hypot

from lead_reception import NAMES, ahead, dot, unit
from passing_targets import held_key
from shot_preparation import metres
from short_pass_projection import UNIT
from tactical_context import direction


def read(state):
    side, carrier = state["possession"]
    shirt = state["active"]
    if (shirt <= 0 or state["score"][1] or side == 0 or state["mode"] != "normal" or
            not -.98 < state["ball"][0] < -.025 or state["ball"][2] > 1.5):
        return None
    body, ball = metres(state["ours"][shirt]), metres(state["ball"])
    gap = dist(body, ball)
    if gap > 8:
        return None
    velocity = metres(state["ours_direction"][shirt])
    flight = metres(state["ball_direction"])
    enemy = min((dist(ball, metres(p)), j) for j,(p,on) in enumerate(zip(state["theirs"],state["theirs_active"])) if on)[1]
    rival_pos = metres(state["theirs"][enemy])
    if dist(rival_pos, ball) > 7:
        return None
    rival_v = metres(state["theirs_direction"][enemy])
    gaps = [dist(ahead(body,velocity,t),ahead(ball,flight,t)) for t in (1,2,3,4,5)]
    when = min(range(1,6), key=lambda t: gaps[t-1])
    future_ball = ahead(ball,flight,when)
    future_rival = ahead(rival_pos,rival_v,when)
    towards = unit(ball[0]-body[0],ball[1]-body[1])
    heading = held_key(state)
    to_goal = unit(-54.4-ball[0],-ball[1])
    space = dist(future_rival,future_ball)
    return dict(shirt=shirt, side=side, carrier=carrier, rival=enemy, body=body, ball=ball, v=velocity,
                enemy=rival_pos, ev=rival_v, bv=flight, gap=gap, gaps=gaps, when=when, meet=future_ball,
                rival_meet=future_rival, room=space, depth=54.4+ball[0], to_goal=to_goal,
                toward=towards, heading=heading, sprint="sprint" in state["sticky"],
                height=state["ball"][2], vertical=state["ball_direction"][2])


def vector(f):
    v=f["v"];bv=f["bv"];rv=f["ev"];to=f["toward"]
    speed=hypot(*v);enemy_gap=dist(f["enemy"],f["ball"])
    body_side=(f["body"][0]-f["ball"][0],f["body"][1]-f["ball"][1])
    return [float(f["side"]==1), f["gap"], enemy_gap, *f["gaps"], min(f["gaps"]), f["when"]/5,
            f["room"], min(f["gaps"])-f["room"], f["height"], f["vertical"], speed,hypot(*bv),hypot(*rv),
            dot(v,to), dot(bv,to), dot(rv,to), dot(body_side,f["to_goal"]),
            dot(UNIT.get(f["heading"],(0.,0.)),to), float(f["sprint"]), f["depth"]/30,
            abs(f["ball"][1])/30, f["gap"]-min(f["gaps"]), speed*f["gap"]]


def probability(x,model):
    score=model["bias"]+sum(w*max(-3,min(3,(v-m)/s)) for w,v,m,s in
                            zip(model["weights"],x,model["mean"],model["scale"],strict=True))
    return 1/(1+exp(-max(-30,min(30,score))))


def directions(f):
    x,y=f["meet"];u,v=f["to_goal"]
    # The goal-side shoulder closes the direct path even when the duel is lost.
    near=(x+.95*u,y+.95*v)
    away=unit(x-f["rival_meet"][0],y-f["rival_meet"][1])
    far=(x+.95*away[0],y+.95*away[1])
    return {name:direction(point,f["body"]) for name,point in (("ball",f["meet"]),("inside",near),("shield",far))}


def warning(state,model):
    f=read(state)
    if f is None:return
    x=vector(f)
    early=probability(x,model["heads"]["early"])
    if early<model["thresholds"]["early"]:return
    risk=probability(x,model["heads"]["brief"])
    if risk>=model["thresholds"]["brief"]:
        return dict(f,early=early,risk=risk)


def movement_options(state,early=None):
    shirt=state["active"]
    if shirt<1 or state["mode"]!="normal":return {}
    me=metres(state["ours"][shirt]);ball=metres(state["ball"])
    if early is None:
        j=min((dist(ball,metres(p)),i) for i,(p,on) in enumerate(zip(state["theirs"],state["theirs_active"])) if on)[1]
        rival=metres(state["theirs"][j]);exit_dir=unit(ball[0]-rival[0],ball[1]-rival[1])
        goal=unit(-54.4-ball[0],-ball[1])
        options={name:direction(target,me) for name,target in (
            ("ball",ball),("inside",ahead(ball,goal,1.25)),("shield",ahead(ball,exit_dir,1.5)))}
    else:options=directions(early)
    options["brake"]="R" if "sprint" in state["sticky"] else "x" if held_key(state) else "5"
    return options


MOVEMENT = {**NAMES, "5": "hold current controls", "R": "release sprint",
            "r": "start sprinting", "x": "release movement"}


def compared_runs(state, race, original, inside, show_motion=False):
    """Describe the movement each button requests, including moves that preserve a sticky direction."""
    horizon = 3
    ball = ahead(race["ball"], race["bv"], horizon)
    rival = ahead(race["enemy"], race["ev"], horizon)
    speed = hypot(*race["v"])
    holding = race["heading"]
    rival_bearing = unit(race["enemy"][0]-race["body"][0],race["enemy"][1]-race["body"][1])
    closing_speed = dot(race["v"],rival_bearing)
    show_motion = show_motion and closing_speed > .12
    def describe(key, role):
        heading = key if key in UNIT else None if key=="x" else holding
        axis = UNIT.get(heading,(0.,0.))
        sprint = key=="r" or (race["sprint"] and key!="R")
        stride = min(.86 if sprint else .62,max(.32,speed+.14))
        step = tuple(.5*(v+stride*u) for v,u in zip(race["v"],axis))
        body = ahead(race["body"],step,horizon)
        side = dot((body[0]-ball[0],body[1]-ball[1]),race["to_goal"])
        where = "goal-side" if side>=0 else "beyond ball"
        description = (f"{key}={MOVEMENT[key]}, {role}; estimated ball gap {dist(body,ball):.1f} m, "
                       f"{abs(side):.1f} m {where}")
        if show_motion:
            bearing = unit(rival[0]-ball[0],rival[1]-ball[1])
            between = dot((body[0]-ball[0],body[1]-ball[1]),bearing)
            flank = abs((body[0]-ball[0])*bearing[1]-(body[1]-ball[1])*bearing[0])
            if between > .15 and between < dist(ball,rival) and flank < 1:
                relation = "body in the path from opponent to ball"
            elif between < -.15 and flank < 1:
                relation = "ball between you and opponent along his approach"
            else:
                relation = "body outside the direct challenge line"
            description += f", opponent gap {dist(body,rival):.1f} m, {relation}"
        return description
    labels = [describe(original,"your planned button"),describe(inside,"goal-side approach")]
    if (state["steps_left"]+race["shirt"])%2:labels.reverse()
    owner = "loose" if race["side"]==-1 else f"held by opponent #{race['carrier']}"
    score = "-".join(map(str,state["score"]))
    motion = ""
    if show_motion:
        rival_speed = -dot(race["ev"],rival_bearing)
        motion = (f"Your current stride takes you toward #{race['rival']} at {closing_speed*10:.1f} m/s. "
                  f"The gap between you is {dist(race['body'],race['enemy']):.1f} m and "
                  f"{'closing' if closing_speed+rival_speed>0 else 'opening'} at {abs(closing_speed+rival_speed)*10:.1f} m/s. "
                  "Consider who would have the next touch after contact. ")
    return (f"Score {score}. Our goal is left. Ball {owner}, {race['depth']:.0f} m from our goal line. "
            f"You control @ #{race['shirt']}, {race['gap']:.1f} m from ball. Held direction "
            f"{NAMES.get(holding,'none')}, sprint {'on' if race['sprint'] else 'off'}. {motion}"
            f"Movement estimates 0.3 s ahead. Opponent #{race['rival']} projects "
            f"{dist(rival,ball):.1f} m from ball. "+" | ".join(labels))


def choice(rows, index, original, config):
    """Give Inkling the footrace and the available approaches before possession resolves."""
    if original not in MOVEMENT:
        return None
    state = rows[index]["state"]
    if state["possession"][0] == 0 or state["score"][1]:
        return None
    lookback=config.get("minimum_warning_gap",13)-1
    if any(row.get("crowded_warning") for row in rows[max(0, index-lookback):index]):
        return None
    race = warning(state, config["model"])
    if race is None:
        return None
    moves = movement_options(state, race)
    names = {"inside": "cover the goal-side shoulder", "ball": "meet the ball",
             "shield": "approach the shoulder away from the rival", "brake": "ease the approach"}
    paths = {original: []}
    for approach in config["approaches"]:
        paths.setdefault(moves[approach], []).append(names[approach])
    if len(paths) == 1:
        return None
    if config.get("compare_runs"):
        assert config["approaches"]==["inside"]
        text=compared_runs(state,race,original,moves["inside"],config.get("show_closing_motion",False))
        return text,dict(original=original,options=list(paths),rival=race["rival"],phase=race["side"])
    descriptions = []
    for key, roles in paths.items():
        label = MOVEMENT[key]
        if roles:
            label += ", " + " and ".join(roles)
        descriptions.append(f"{key}={label}")
    if (state["steps_left"] + race["shirt"]) % 2:
        descriptions.reverse()
    body_offset = (race["body"][0]-race["ball"][0], race["body"][1]-race["ball"][1])
    goal_side = dot(body_offset, race["to_goal"])
    position = "goal-side of the ball" if goal_side > .5 else "beyond the ball" if goal_side < -.5 else "level with the ball"
    carrier = "Ball loose" if race["side"] == -1 else f"Their #{race['carrier']} has the ball"
    heading = NAMES.get(race["heading"], "none")
    score = "-".join(map(str, state["score"]))
    text = (f"{carrier}. Score {score}. Our goal is left, {race['depth']:.0f} m to our goal line. "
            f"You control @ #{race['shirt']}, {position}, {race['gap']:.1f} m from the ball. "
            f"Held direction {heading}, sprint {'on' if race['sprint'] else 'off'}. "
            f"A contested touch is possible in the next half-second. "
            f"At closest approach, rival #{race['rival']} projects {race['room']:.1f} m from the ball. "
            + " | ".join(descriptions))
    return text, dict(original=original, options=list(paths), rival=race["rival"], phase=race["side"])
