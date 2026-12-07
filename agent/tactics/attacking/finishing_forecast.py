"""Estimate the chance of a goal in the next 48 ticks from two short attacking plans."""
from math import exp

from shooting_window import eligible, geometry


def inputs(g):
    return [g["distance"], g["width"], g["keeper_out"], min(g["keeper_offset"], .18),
            min(g["pressure"], .22), min(g["shot_lane"], .16), min(g["carry_lane"], .16),
            g["alignment"]]


def estimates(g, model):
    z = [(x-m)/s for x,m,s in zip(inputs(g), model["mean"], model["scale"])]
    return {plan: 1/(1+exp(-max(-30,min(30,b[0]+sum(w*x for w,x in zip(b[1:],z))))))
            for plan,b in model["coefficients"].items()}


def messages(game, index):
    from player_context import messages_at
    row = game["decisions"][index]
    features = game["features"].copy()
    model = features.pop("finishing_forecast")
    base = messages_at(dict(game,features=features), index)
    s = row["state"]
    if not eligible(s):
        return base
    if any(r.get("reply")=="s" and r["state"]["active"]==s["active"]
           for r in game["decisions"][max(0,index-5):index]):
        return base
    g = geometry(s)
    rates = estimates(g, model)
    # Keep advice coarse enough to distinguish a real chance from rounding noise.
    pct = {plan: 10*round(prob*10) for plan,prob in rates.items()}
    if max(pct["shoot"],pct["drive"]) <= pct["base"] or max(rates.values()) < .15:
        return base
    text = (f"From similar attacks, the team scored within 5 seconds about {pct['shoot']}% after a shot now, "
            f"{pct['drive']}% after two touches toward goal then a shot, and {pct['base']}% following the usual play. "
            f"s=shoot now | {g['carry']}=carry closer. Usual play options follow. {base[-1]['content']}")
    return [base[0], {"role":"user", "content":text}]
