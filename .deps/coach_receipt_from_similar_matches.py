"""Let Inkling compare a central defensive reception with outcomes from other Hard matches."""
from functools import lru_cache
from math import hypot
from pathlib import Path

from defensive_switch import SWITCH_RULES
from hard_danger_receipt_evals import WINDOW
from hard_evals import check, read, signature
from learn_when_to_keep_defensive_run import features
from outlet_pass_intent import pair
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import M, metres
from show_paired_outcomes_for_receivers import BUTTONS, FIT, OUT, PROMPT, advice, neighbors, wording


LIVE_PROMPT = PROMPT.replace("In this five-second drill a press is released after 0.4 seconds. Subsequent inputs follow the original sequence.",
    "The historical counts describe five-second replays. A press in those replays lasted 0.4 seconds with the other inputs fixed. "
    "In this match you also choose whether to release the press.")
RELEASE = ("You defend the left goal as @. Reassess the press you started. Release it when the carrier has escaped, "
           "a teammate has won the ball, or continuing would leave an open runner. Read the new position. "
           + PRESSURE_RULES + " " + SWITCH_RULES + BALANCED_SUFFIX)


def settings():
    spec = read(OUT/"design.json")
    check(read(OUT/"decision.json")["advance"] and spec["model"] == signature(FIT/"model.json"),
          "Historical evidence did not pass both replay groups or changed")
    return dict(neighbors=spec["neighbors"], min_saves=spec["min_saves"], bank=spec["model"],
                implementation=signature(Path(__file__)), advice_source=signature(Path(advice.__code__.co_filename)),
                feature_source=signature(Path(features.__code__.co_filename)))


@lru_cache(maxsize=1)
def bank(checksum):
    check(signature(FIT/"model.json") == checksum, "Changed training examples")
    return read(FIT/"model.json")["examples"]


def opening(game, t, state):
    # Same observable transfer and refractory period used by the replay evaluator.
    if (state["mode"] != "normal" or (t and game["decisions"][t-1]["state"]["score"] != state["score"])):
        game.pop("prior_receipt_owner", None)
    if state["mode"] != "normal" or state["score"][1]:
        return False
    side, shirt = state["possession"]
    if side < 0:
        return False
    previous = game.get("prior_receipt_owner")
    game["prior_receipt_owner"] = (side, shirt, t)
    if not (side == 1 and shirt > 0 and previous and previous[0] == 1
            and shirt != previous[1] and t-previous[2] <= 40 and state["active"]):
        return False
    x, y = metres(state["ball"])
    if t < game.get("next_receipt", 0) or hypot(M+x,y) > 25 or abs(y) > 15:
        return False
    game["next_receipt"] = t + WINDOW
    return True


def reconsider(game, t, key, choose, cfg):
    s = game["decisions"][t]["state"]
    arrived = opening(game, t, s)
    press = game.get("receipt_press")
    if press:
        button = press["key"]
        native = keys_for(True,True)
        if native[button] not in s["sticky"]:
            del game["receipt_press"]
        elif t >= press["review"] or (press["last_side"] == 1 and s["possession"][0] == 0):
            release = button.upper()
            side, shirt = s["possession"]
            carrier = f'Our #{shirt} has it' if side == 0 else f'Their #{shirt} has it' if side == 1 else "The ball is loose"
            text = (f'@ #{s["active"]}, {s["mode"]} play. {carrier}. Our {native[button].replace("_"," ")} has '
                    f'been held for {(t-press["start"])/10:.1f} s. {release}=release that press | '
                    f'{key}=continue {native[key].replace("_"," ")} with the press held')
            chosen = choose(pair(RELEASE,text))
            check(chosen in (release,key), "Unlisted pressure follow-up")
            game["receipt_log"].append(dict(tick=t, stage="review", usual=key, choice=chosen))
            if chosen == release:
                del game["receipt_press"]
            else:
                press.update(review=t+4,last_side=side)
            return chosen
        else:
            return key
    if not arrived:
        return key
    matched = neighbors(features(s,key), bank(cfg["bank"]))
    proposal = advice(matched,cfg["neighbors"],cfg["min_saves"])
    if proposal is None or BUTTONS[proposal[0]] == key:
        return key
    arm, outcomes = proposal
    alternate = BUTTONS[arm]
    text = wording(s,key,arm,outcomes,cfg["neighbors"])
    chosen = choose(pair(LIVE_PROMPT,text))
    check(chosen in (alternate,key), "Unlisted defensive choice")
    game.setdefault("receipt_log",[]).append(dict(tick=t,stage="receipt",usual=key,offered=alternate,choice=chosen))
    if chosen in ("b","c"):
        game["receipt_press"] = dict(key=chosen,start=t,review=t+4,last_side=1)
    return chosen
