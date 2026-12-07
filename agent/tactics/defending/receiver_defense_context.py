"""Offer Inkling the passing lane to a likely receiver while the opposing passer still has the ball."""
from math import hypot

from demonstration_context import measurements
from demonstration_scout import scores, weights as scout_weights
from opponent_receiver import METRES, NO_PASS, encode, probabilities, weights
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    n = s["active"]
    side, owner = s["possession"]
    bx, by = xy(s["ball"])
    if side != 1 or not owner or not n or s["mode"] != "normal" or bx > .05:
        return None
    mx, my = xy(s["ours"][n])
    gap = hypot(mx-bx, my-by)
    if gap*METRES < 3:
        return None
    others = [xy(p) for i, (p, on) in enumerate(zip(s["ours"], s["ours_active"])) if on and i not in (0,n)]
    partner = min(hypot(x-bx, y-by) for x, y in others)
    if partner > gap + .02:
        return None
    cfg = game["features"]["receiver_defense"]
    x, mask = encode(s)
    probabilities_by_player = probabilities(x, mask, weights(cfg["path"], cfg["sha256"]))[:NO_PASS]
    likely = int(probabilities_by_player.argmax())
    if probabilities_by_player[likely] < .23:
        return None
    if cfg["target"] == "nearest":
        likely = min((i for i in range(1, NO_PASS) if mask[i]), key=lambda i:x[i,16])
    if likely == 0:
        return None
    rx, ry = xy(s["theirs"][likely])
    if rx > bx+.08:
        return None
    ux, uy = xy(s["theirs_direction"][likely])
    rx += 5*ux
    ry += 5*uy
    # Meet the runner on the goal side, slightly inside the incoming passing lane.
    to_goal = max(.001, hypot(-1-rx, -ry))
    to_passer = max(.001, hypot(bx-rx, by-ry))
    tx = rx + .042*(-1-rx)/to_goal + .035*(bx-rx)/to_passer
    ty = ry + .042*(-ry)/to_goal + .035*(by-ry)/to_passer
    distance = hypot(tx-mx, ty-my)*METRES
    if not 1.5 <= distance <= 16:
        return None
    dx, dy = xy(s["ours_direction"][n])
    route = direction((tx,ty), (mx+2*dx,my+2*dy))
    if route == "5":
        return None
    proposed = "r" if distance>5 and held_key(s)==route and "sprint" not in s["sticky"] else route
    scout = game["features"]["demonstration_scout"]
    usual = ACTION_KEYS[int(scores(measurements(s,rows[max(0,index-4):index]),
                                   scout_weights(scout["path"],scout["sha256"])).argmax())]
    if proposed == usual:
        return None
    opts = {proposed:"sprint to screen the passing lane" if proposed=="r" else "screen the runner's passing lane",
            usual:KEY_TO_ACTION[usual].replace("_"," ")}
    zone = "central" if abs(ry)<.20 else "wide"
    distance_text = "within 5 m" if distance<=5 else "5 to 10 m" if distance<=10 else "10 to 16 m"
    backup = "A teammate is closer to the passer." if partner < gap else "A teammate is alongside @ in the press."
    text = (f"Their carrier still has the ball. {backup} A {zone} opponent could receive. "
            f"The goal-side edge of that passing lane is {KEY_TO_ACTION[route].replace('_',' ')} of @, {distance_text}. "
            + " | ".join(f"{k}={opts[k]}" for k in ACTION_KEYS if k in opts))
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
