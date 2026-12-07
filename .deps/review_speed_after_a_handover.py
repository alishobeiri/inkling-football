"""Reopen the speed decision when a new defender or carrier is involved or the gap closes."""
from math import dist

from brake_before_the_shot import COOLDOWN, SYSTEM, offer
from outlet_pass_intent import pair
from shot_preparation import metres


def next_offer(game, t, key):
    s = game["decisions"][t]["state"]
    if s["score"][1]:
        return
    side, shirt = s["possession"]
    if s["mode"] != "normal" or side == 0:
        game.pop("speed_duel", None)
        game.pop("last_speed_carrier", None)
        return
    if side == 1:
        game["last_speed_carrier"] = shirt
    text = offer(s, key)
    if text is None:
        return
    close = dist(metres(s["ours"][s["active"]]), metres(s["ball"])) <= 2.5
    participants = (s["active"], game.get("last_speed_carrier"))
    prior = game.get("speed_duel")
    if prior:
        tick, pair_before, was_close = prior
        elapsed = t - tick
        if elapsed < 6 or (elapsed < COOLDOWN and participants == pair_before and (was_close or not close)):
            return
    game["speed_duel"] = (t, participants, close)
    return text


def reconsider(game, t, key, choose):
    text = next_offer(game, t, key)
    if text is None:
        return key
    choice = choose(pair(SYSTEM, text))
    if choice not in (key, "R"):
        raise ValueError("Unlisted speed choice after handover")
    return choice
