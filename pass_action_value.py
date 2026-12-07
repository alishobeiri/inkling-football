"""Estimate scoring and concession probabilities for a short pass before the kick."""
from math import dist, sqrt
from passing_target_comparison import probability


def action_vectors(rows, relative, pass_types=False):
    vectors = []
    for row in rows:
        x, d = row["x"], row["dest"]
        origin, gain, length, lane, room = x[0], x[2], row["length"], x[6], x[7]
        near_attack = max(0, (origin+15)/70)
        near_defence = max(0, (15-origin)/70)
        vectors.append([*x, *d, length, sqrt(length), near_attack*gain, near_attack*lane,
                        near_attack*room, near_attack*length, near_defence*lane,
                        near_defence*room, near_defence*length, float(row.get("keeper",False))])
        if pass_types:
            for key in ("l","h"):
                on=float(row["kick"]==key)
                vectors[-1].extend([on,on*gain,on*length,on*lane,on*near_attack,on*near_defence])
    if relative:
        # These differences compare available teammates in this observation alone.
        for_index = [2,3,6,7,9,13,17,18,20]
        means = [sum(v[j] for v in vectors)/len(vectors) for j in for_index]
        shortest = min(r["length"] for r in rows)
        vectors = [v+[v[j]-avg for j,avg in zip(for_index,means)]+[r["length"]-shortest]
                   for r,v in zip(rows,vectors)]
    return vectors


def probabilities(rows, model):
    result = []
    for x in action_vectors(rows,model["relative"],model.get("pass_types",False)):
        gf = probability(dict(vector=x),model["goals_for"])
        ga = (1-gf)*probability(dict(vector=x),model["concede_without_scoring"])
        result.append(dict(score=gf,concede=ga,value=100*(gf-ga)))
    return result


def rank_passes(state,model):
    from onside_passing import POWER,margin
    from moving_offside import projection
    from outlet_value import destination_features,options,route_features
    from short_pass_projection import ranked_receivers
    from shot_preparation import metres
    rows=[]
    for target in options(state):
        for key in (("p","l","h") if model.get("pass_types") else ("p",)):
            aim=target["aim"]
            shirt=target["shirt"] if key=="p" else ranked_receivers(state,aim,6,54.4*POWER[key])[0][1]
            choice=dict(aim=aim,shirt=shirt)
            rows.append(dict(**choice,kick=key,keeper=state["active"]==0,
                 length=dist(metres(state["ball"]),metres(state["ours"][shirt])) if model.get("pass_types") else target["length"],
                 x=route_features(state,choice),dest=destination_features(state,choice),
                 offside_risk=max(margin(state,shirt),projection(state,shirt,5))>-.4))
    if not rows:return []
    ranked=[dict(shirt=r["shirt"],aim=r["aim"],kick=r["kick"],offside_risk=r["offside_risk"],**p)
            for r,p in zip(rows,probabilities(rows,model),strict=True)]
    return sorted(ranked,key=lambda r:(-r["value"],r["shirt"]))
