"""Rank the standard native buttons by what they can do on this decision."""
from math import hypot

import numpy as np

from player_context import ACTION_KEYS, ACTIONS


DIRECTIONS = frozenset(ACTIONS[1:9])
KICKS = ("p", "l", "h", "s")
INDEX = {key: i for i, key in enumerate(ACTION_KEYS)}


def inactive_buttons(state):
    held = state["sticky"]
    inactive = set()
    if "sprint" not in held:
        inactive.add("R")
    if "dribble" not in held:
        inactive.add("D")
    if DIRECTIONS.isdisjoint(held):
        inactive.add("x")
    if state["mode"] != "normal":
        inactive.add("t")
    if state["mode"] == "throw_in":
        inactive.update(("h", "s"))
    return inactive


def held_buttons(state):
    return [key for key, name in zip(ACTION_KEYS, ACTIONS) if name in state["sticky"]]


def distant_touch(state, distance_m=5):
    """Conservative short-horizon estimate. A low-ranked kick can still be selected."""
    n = state["active"]
    if state["mode"] != "normal" or state["possession"] == [0, n]:
        return False
    x, y = state["ours"][n]
    vx, vy = state["ours_direction"][n]
    bx, by = state["ball"][:2]
    dx, dy = state["ball_direction"][:2]
    return all(hypot((bx-x+i*(dx-vx))*54.4, (by-y+i*(dy-vy))*83.6) > distance_m
               for i in range(5))


SLIDE_POLICIES = ("slide_reach", "slide_reach_own_half")


def distant_slide(state, policy):
    return (policy in SLIDE_POLICIES and state["active"] != 0 and state["possession"][0] != 0
            and (policy == "slide_reach" or state["ball"][0] < 0) and distant_touch(state, 7))


def ranked_scores(state, scores, policy):
    if policy is None:
        return scores
    if policy not in ("engine", "distinct", "reach", "duplicate_only", *SLIDE_POLICIES):
        raise ValueError(f"Unknown action availability policy {policy!r}")
    result = scores.copy()
    inactive = inactive_buttons(state)
    if policy in ("distinct", "reach"):
        # Keep the strongest learned preference for continuing exactly as we are.
        duplicates = held_buttons(state) + [k for k in inactive if k in ("x", "R", "D")]
        hold = INDEX["5"]
        for key in duplicates:
            result[hold] = max(result[hold], result[INDEX[key]])
        inactive.update(duplicates)
    for key in inactive:
        result[INDEX[key]] = -np.inf
    if distant_slide(state, policy):
        result[INDEX["t"]] -= 3.0
    if policy == "duplicate_only" or policy in SLIDE_POLICIES:
        # Retain the preferred button and its wording if the first two do the same thing.
        continuing = {INDEX[k] for k in ["5", *held_buttons(state)]}
        first, second = np.argsort(-result)[:2]
        if first in continuing and second in continuing:
            for idx in continuing - {first}:
                result[idx] = -np.inf
    if policy == "reach" and distant_touch(state):
        for key in KICKS:
            result[INDEX[key]] -= 2.0
    return result
