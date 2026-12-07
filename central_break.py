"""Show recovery and handoff options during an opponent's central run toward goal."""
from math import hypot

from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy

GUIDE = (
    "You control @ and our goal is on the left. Read the opponent's run and the other defenders. "
    "A switch uses one tick while everyone keeps moving. Check who you control on the next tick. "
    "If a teammate already screens the route, give them room. If the route is open, get between "
    "the ball and our goal. Choose one of the displayed buttons."
)


def situation(rows, index):
    s = rows[index]["state"]
    n = s["active"]
    side, carrier = s["possession"]
    if not n or s["mode"] != "normal" or side == 0 or index < 6:
        return None
    bx, by = xy(s["ball"])
    if not -.86 < bx < .06 or abs(by) * 54.4 > 16 or s["ball"][2] > 2.8:
        return None
    history = []
    for row in reversed(rows[max(0, index-15):index]):
        past = row["state"]
        if past["mode"] != "normal" or past["score"] != s["score"] or past["possession"][0] == 0:
            break
        history.append(row)
    if len(history) < 6 or (side == -1 and not any(r["state"]["possession"][0] == 1 for r in history)):
        return None
    past_x, past_y = xy(history[5]["state"]["ball"])
    if (past_x - bx) * 54.4 < 2.2:
        return None
    vx, vy = (bx - past_x)/6, (by - past_y)/6
    # A rolling or airborne ball can travel faster than its last carrier.
    if side == 1:
        vx, vy = xy(s["theirs_direction"][carrier])
    px = max(-.98, bx + min(0., 5*vx) - .045)
    py = (by + 5*vy) * (1 + px) / (1 + bx)
    players = {i: xy(p) for i,p in enumerate(s["ours"]) if i and s["ours_active"][i]}
    if n not in players or len(players) < 2:
        return None
    distances = {i: 54.4*hypot(px-x, py-y) for i,(x,y) in players.items()}
    other = min((i for i in players if i != n), key=distances.get)
    mx, my = players[n]
    ux, uy = xy(s["ours_direction"][n])
    aim = direction((px,py), (mx+2*ux,my+2*uy))
    held = held_key(s)
    sprint = "sprint" in s["sticky"]
    if aim == "5":
        recover = "x" if held else "5"
    elif aim == held:
        recover = "r" if not sprint and distances[n] > 4 else "5"
    else:
        recover = aim
    ball_gaps = {i: 54.4*hypot(x-bx,y-by) for i,(x,y) in players.items()}
    close_pair = ball_gaps[n] < 3.5 and min(v for i,v in ball_gaps.items() if i != n) < 2.5
    recent_tap = next((age for age,r in enumerate(history,1) if r.get("reply") == "w"),None)
    switched = (recent_tap is not None and recent_tap <= 6
                and any(r["state"]["active"] != n for r in history[:recent_tap]))
    return dict(loose=side == -1, goalside=mx <= bx, gap=distances[n],
                advantage=distances[n]-distances[other], recover=recover,
                supported=distances[other] < 4, close_pair=close_pair, switched=switched,
                can_switch=recent_tap is None or recent_tap >= 7)


def briefing(game,index):
    from concession_risk import messages as ranked_messages
    f = situation(game["decisions"], index)
    if f is None:
        return None
    cfg = game["features"]["central_break"]
    base = ranked_messages(game,index)[-1]["content"].split("preference is ")[1][0]
    held = held_key(game["decisions"][index]["state"])
    ability = (f["advantage"] >= 3 or f["close_pair"]) and f["can_switch"] and cfg["switch"]
    route = f["recover"]
    options = {route: ("continue on the present route" if route == "5" else
                       "sprint on the present route" if route == "r" else
                       "release movement" if route == "x" else
                       f"move {KEY_TO_ACTION[route].replace('_',' ')} toward the projected route to goal")}
    sticky = game["decisions"][index]["state"]["sticky"]
    base_keeps = base in ("5", held) or (base == "r" and "sprint" in sticky) or (base == "d" and "dribble" in sticky)
    if not (route == "5" and base_keeps):
        options.setdefault(base, KEY_TO_ACTION[base].replace("_"," ") if base != "5" else "keep current controls")
    if ability:
        options["w"] = "request a different defender"
    if len(options) < 2:
        return None
    play = "Loose ball running through the middle." if f["loose"] else "Their carrier is breaking through the middle."
    gap = "within 4 m of" if f["gap"] < 4 else "4–10 m from" if f["gap"] < 10 else "over 10 m from"
    place = "goal-side" if f["goalside"] else "behind play"
    teammate = ("Another defender is within 4 m of that route." if f["supported"] else
                "Another defender is closer to that route." if f["advantage"] >= 3 else
                "Two defenders are close to the ball." if f["close_pair"] else
                "No teammate is near that route.")
    who = "The switch changed your shirt. " if f["switched"] else ""
    text = f"{play} {who}@ is {place}, {gap} the projected route to goal. {teammate}"
    order = sorted(options, key=(*ACTION_KEYS,"w").index, reverse=cfg.get("reverse",False))
    return text+" "+" | ".join(f"{k}={options[k]}" for k in order), tuple(order)


def messages(game,index):
    cue = briefing(game,index)
    if cue is None:
        return None
    return [dict(role="system",content=game["features"]["central_break"]["system"]),
            dict(role="user",content=cue[0])]
