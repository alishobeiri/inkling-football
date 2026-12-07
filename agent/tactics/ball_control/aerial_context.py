"""Describe where an incoming cross will descend and let Inkling choose its response."""
from aerial_defense import button, incoming, read_flight
from demonstration_context import measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION


def messages(game, index):
    rows = game["decisions"]
    s = rows[index]["state"]
    if s["active"] == 0 or s["mode"] != "normal" or s["possession"][0] != -1 or s["ball"][0] >= -.55:
        return None
    start = index
    while start >= max(0, index-15):
        previous = rows[start]["state"]
        if previous["possession"][0] != -1 or previous["mode"] != "normal":
            return None
        if incoming(previous) and (start == 0 or not incoming(rows[start-1]["state"])):
            break
        start -= 1
    else:
        return None
    if rows[index]["frame"] - rows[start]["frame"] >= 16:
        return None
    _, f = read_flight(s)
    approach = button(s, "meet_shot")
    cfg = game["features"]["demonstration_scout"]
    rank = scores(measurements(s,rows[max(0,index-4):index]),weights(cfg["path"],cfg["sha256"]))
    usual = ACTION_KEYS[int(rank.argmax())]
    if usual == approach:
        return None
    distance = "within three metres" if f["gap"] < .055 else "three to eight metres" if f["gap"] < .147 else "over eight metres"
    contest = "An attacker is close to it" if f["opponent_gap"] < .092 else "No attacker is within five metres of it"
    eta = "now" if f["ticks_to_header"] < 2 else "in under half a second" if f["ticks_to_header"] < 5 else "in half a second or more"
    action = ("use the shot button to clear the ball as it drops" if approach == "s" else
              "hold at the projected landing point" if approach == "5" else
              "move "+KEY_TO_ACTION[approach].replace("_"," ")+" toward the projected landing point")
    options = {approach:action, usual:KEY_TO_ACTION[usual].replace("_"," ")}
    text = (f"Incoming ball in our penalty area. It reaches playable height {eta}. "
            f"The predicted landing point is {distance} from @. {contest}. "
            + " | ".join(f"{key}={options[key]}" for key in ACTION_KEYS if key in options))
    return [{"role":"system","content":game["features"]["incoming_cross"]["system"]},{"role":"user","content":text}]
