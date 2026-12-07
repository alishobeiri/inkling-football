"""Give Inkling extra time and match geometry on decisions close to either goal."""
from math import hypot
from duel_context import report as duel_report
from game_management import report as match_report
from sampling_protocol import DELIBERATION
from tactical_context import xy


def messages(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    previous = rows[index-1]["state"] if index else None
    config = game["features"]
    report = duel_report(state, previous, config) if "duel" in config else match_report(state, config)
    system = game["system_prompt"]
    side, owner = state["possession"]
    ball = xy(state["ball"])
    active = state["active"]
    me = xy(state["ours"][active])
    cfg = config["deliberation"]
    at_risk = side == 1 and ball[0] < cfg.get("defend_x", -.55)
    shooting = side == 0 and owner == active and ball[0] > cfg.get("attack_x", .63)
    if state["mode"] == "normal" and " | " in report and (at_risk or shooting):
        system += "\n" + DELIBERATION
        if shooting:
            near = min((hypot(x-me[0], y-me[1]) for p,on in zip(state["theirs"],state["theirs_active"])
                        if on for x,y in [xy(p)]), default=2)
            central = "central" if abs(ball[1]) < .13 else "wide"
            keeper = "advanced" if state["theirs"][0][0] < .82 else "near goal"
            room = "within tackling distance" if near < .065 else "several strides away"
            info = f"@ is {central}; their keeper is {keeper}; nearest defender is {room}."
        else:
            gap = hypot(ball[0]-me[0], ball[1]-me[1])
            flank = "near the wing" if abs(ball[1]) > .24 else "in the central channel"
            range_label = "within a tackle" if gap < .045 else "a few strides away" if gap < .13 else "far away"
            cover = sum(1 for i,p in enumerate(state["ours"]) if i not in (0,active)
                        and state["ours_active"][i] and p[0] < ball[0] and abs(xy(p)[1]-ball[1]) < .19)
            info = f"The ball is {flank}, {range_label}. Other goal-side defenders in this channel: {min(cover,2)}."
        report = info + "\n" + report
    return [{"role":"system", "content":system}, {"role":"user", "content":report}]
