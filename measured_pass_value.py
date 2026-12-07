"""A smoothed table of 30-second pass values in units of net goals per attempt."""

from math import dist
from onside_passing import POWER,margin
from moving_offside import projection
from outlet_value import options
from short_pass_projection import ranked_receivers
from shot_preparation import metres


def zone(x):
    return "defence" if x < -.32 else "attack" if x > .32 else "middle"


def estimate(table, field, nearby, key):
    action = ("near" if nearby else "other")+"-"+key
    cell = table["zones"][field]
    return cell["baseline"] + cell["actions"][action]["advantage"]


def rank(state, table):
    targets=options(state)
    if not targets:
        return []
    nearest=min(targets,key=lambda o:o["length"])["aim"]
    field=zone(state["ball"][0])
    rows=[]
    for o in targets:
        aim=o["aim"]
        for key in ("p","l","h"):
            shirt=o["shirt"] if key=="p" else ranked_receivers(state,aim,6,54.4*POWER[key])[0][1]
            exposed=max(margin(state,shirt),projection(state,shirt,5))>-.4
            value=estimate(table,field,aim==nearest,key)
            rows.append(dict(shirt=shirt,aim=aim,kick=key,offside_risk=exposed,
                length=dist(metres(state["ball"]),metres(state["ours"][shirt])),
                value=100*value,advantage=100*(value-table["zones"][field]["baseline"])))
    return sorted(rows,key=lambda r:(-r["value"],r["aim"]!=nearest,r["kick"]!="p",r["shirt"]))


def rank_with_players(state, model):
    from player_pass_value import adjustment, features, place
    targets = options(state)
    if not targets:
        return []
    table = model["baseline"]
    nearest = min(targets,key=lambda t:t["length"])["aim"]
    rows = rank(state, table)
    ref = next(r for r in rows if r["aim"]==nearest and r["kick"]=="p")
    ref_vector = features(state, ref, nearest, model["mode"])
    baseline = table["zones"][zone(state["ball"][0])]["baseline"]
    for row in rows:
        delta = adjustment(features(state,row,nearest,model["mode"]),ref_vector,model)
        row.update(value=100*(baseline+delta),advantage=100*delta,
                   receiver=place(state,row["shirt"],projected_receiver=True))
    return sorted(rows,key=lambda r:(-r["value"],r["aim"]!=nearest,r["kick"]!="p",r["shirt"]))
