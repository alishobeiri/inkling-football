"""Rank controls from observed examples of complete contested recoveries."""
import numpy as np

from action_availability import ranked_scores
from central_regain import regain
from demonstration_context import measurements
from demonstration_scout import scores, weights
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import xy


def start_of_recovery(rows, index):
    current = rows[index]["state"]
    for start in range(index, max(-1, index - 25), -1):
        s = rows[start]["state"]
        if s["mode"] != "normal" or s["score"] != current["score"] or s["possession"][0] == 1:
            break
        if not start or s["possession"][0] != 0 or rows[start-1]["state"]["possession"][0] == 0:
            continue
        if not regain(rows, start):
            continue
        shirt = s["active"]
        received = next((j for j in range(start + 1, index + 1)
                         if rows[j]["state"]["possession"][0] == 0
                         and rows[j]["state"]["possession"][1] != shirt), None)
        if received is not None:
            receiver = rows[received]["state"]["possession"][1]
            if index - received >= 3 or any(rows[j]["state"]["active"] != receiver
                                            for j in range(received, index + 1)):
                return None
        return start
    return None


def inputs(rows, index, start, scout):
    s = rows[index]["state"]
    past = rows[max(0, index - 4):index]
    facts = measurements(s, past)
    prior = scores(facts, scout)
    centered = prior - max(prior)
    n = s["active"]
    origin = rows[start]["state"]["active"]
    bx, by = xy(s["ball"])
    x, y = xy(s["ours"][n])
    v = list(facts.values()) + list(centered)
    v.extend((index-start, n == origin, s["possession"] == [0, origin], s["ball_direction"][2]))
    for team in ("ours", "theirs"):
        available = [j for j, on in enumerate(s[team+"_active"]) if on and (team != "ours" or j != n)]
        available.sort(key=lambda j:sum((a-b)**2 for a,b in zip(xy(s[team][j]), (bx,by))))
        for j in available[:3]:
            px, py = xy(s[team][j])
            dx, dy = xy(s[team+"_direction"][j])
            v.extend(((px-x)*54.4, (py-y)*54.4, dx*54.4, dy*54.4))
    for lag in (1, 2, 3):
        last = past[-lag].get("reply") if len(past) >= lag else None
        v.extend(last == key for key in ACTION_KEYS)
    return np.asarray(v, dtype=np.float32), centered


def preference(x, prior, params):
    z = np.clip((x-params["mean"])/params["scale"], -5, 5)
    z = np.maximum(z@params["w0"] + params["b0"], 0)
    return .5*prior + z@params["w1"] + params["b1"]


def messages(game, index):
    rows, fs = game["decisions"], game["features"]
    start = start_of_recovery(rows, index)
    if start is None:
        return None
    cfg, scout = fs["recovery_sequence"], fs["demonstration_scout"]
    x, prior = inputs(rows, index, start, weights(scout["path"], scout["sha256"]))
    s = rows[index]["state"]
    logits = preference(x, prior, weights(cfg["path"], cfg["sha256"]))
    ranked = ranked_scores(s, logits, fs.get("action_availability"))
    top = [ACTION_KEYS[j] for j in np.argsort(-ranked)[:2]]
    carrier = rows[start]["state"]["active"]
    if index == start:
        phase = "You just won it under pressure in our half."
    elif s["active"] == carrier:
        phase = "Still controlling the original ball winner."
    elif s["possession"] == [0,s["active"]]:
        phase = "You now control the receiver on their first touch."
    else:
        phase = "The ball is in flight. You now control a potential receiver."
    previous = rows[index-1].get("reply") if index else None
    if previous in ("p","h","l"):
        phase += " Last input was a "+KEY_TO_ACTION[previous].replace("_"," ")+"."
    labels = [f"{k}={KEY_TO_ACTION[k].replace('_',' ')}" for k in top]
    return [dict(role="system", content=cfg["system"]),
            dict(role="user", content=phase+" Similar recoveries favor "+labels[0]+". Alternative "+labels[1]+".")]
