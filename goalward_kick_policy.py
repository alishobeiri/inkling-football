"""Replayable hosted choices for the own-goal momentum prompt."""
from goalward_kick_context import LOFT_SYSTEM, SYSTEM, choose_kick, offer
from outlet_pass_intent import pair
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX


def systems(cfg):
    base = [SYSTEM, LOFT_SYSTEM] if cfg["describe_loft"] else [SYSTEM]
    return base + [s.removesuffix(MENU_SUFFIX) + BALANCED_SUFFIX for s in base]


def reconsider(game, tick, original, choose):
    row = game["decisions"][tick]
    loft = game["features"]["goalward_kick"]["describe_loft"]
    chosen, votes = choose_kick(row["state"], original, choose, rank_on_split=True, describe_loft=loft)
    if votes:
        row["goalward_kick"] = dict(original=original, votes=votes)
    return chosen


def messages(game, tick):
    row = game["decisions"][tick]
    tag = row["goalward_kick"]
    original, votes = tag["original"], tag["votes"]
    loft = game["features"]["goalward_kick"]["describe_loft"]
    text = offer(row["state"], original, describe_loft=loft)[0]
    system = LOFT_SYSTEM if loft and original == "h" else SYSTEM
    if votes[0] != votes[1]:
        system = system.removesuffix(MENU_SUFFIX) + BALANCED_SUFFIX
    return pair(system, text)
