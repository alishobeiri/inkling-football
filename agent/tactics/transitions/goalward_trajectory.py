"""Check where an outfielder's observed run would cross our goal line."""
from shot_preparation import metres


def crosses_between_posts(s):
    x, y = metres(s["ball"])
    vx, vy = metres(s["ours_direction"][s["active"]])
    if vx >= 0 or x <= -54.4:
        return False
    crossing_y = y + (x + 54.4) * vy / -vx
    return abs(crossing_y) <= 3.66


def reconsider(game, tick, original, choose):
    if original not in ("s", "h") or not crosses_between_posts(game["decisions"][tick]["state"]):
        return original
    from goalward_kick_policy import reconsider as review_kick
    return review_kick(game, tick, original, choose)
