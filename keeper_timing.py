"""Let Inkling see whether its keeper has had time to reach a breakaway after being called out."""
from math import hypot

from phase_controls import KEEPER_RULES
from tactical_context import direction, xy


def messages(game, index):
    from player_context import messages_at
    cfg = game["features"].copy()
    timing = cfg.pop("keeper_timing")
    base = messages_at(dict(game, features=cfg), index)
    if KEEPER_RULES not in base[0]["content"]:
        return base
    rows = game["decisions"]
    s = rows[index]["state"]
    previous = next((r for r in reversed(rows[max(0,index-16):index]) if r.get("reply") in ("g","G")), None)
    elapsed = previous["state"]["steps_left"]-s["steps_left"] if previous else 100
    held = "keeper_rush" in s["sticky"]
    if not held and previous and previous["reply"] == "G" and elapsed <= timing["cooldown_ticks"]:
        # The normal outfield menu occupies the ticks after recalling the keeper.
        cfg.pop("keeper_rush")
        return messages_at(dict(game, features=cfg), index)
    if not held or "unscreened breakaway" not in base[-1]["content"]:
        return base
    ball = xy(s["ball"])
    keeper = xy(s["ours"][0])
    target = direction(ball, xy(s["ours"][s["active"]]))
    gap = hypot(keeper[0]-ball[0],keeper[1]-ball[1]) * 54.4
    timing_text = "was just called off the line" if elapsed <= 4 else "is still being called out"
    distance = "within five metres" if gap < 5 else "five to twelve metres away" if gap < 12 else "over twelve metres away"
    outfield = "keep @'s current movement" if target == "5" else "track the ball with @"
    text = (f"Our keeper {timing_text} and is {distance} from the ball. The direct threat is still there. "
            f"{target}={outfield} while the keeper continues to close | G=turn the keeper back toward the line now")
    return [base[0], {"role":"user","content":text}]
