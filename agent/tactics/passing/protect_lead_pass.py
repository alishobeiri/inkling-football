"""When protecting a lead, reassess marginal short passes before risking an offside restart."""
from math import dist
from moving_offside import projection
from offside_guard import onside_outlet
from onside_passing import margin
from passing_targets import held_key,receivers
from tactical_context import xy

def protecting(s):
    ours,theirs=s["score"]
    return ours-theirs>=2 or (ours>theirs and s["steps_left"]<=1500)

def can_turn_for_support(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return False
    rival_gap=min(dist(xy(p),xy(s["ours"][n]))*54.4 for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    outlet=onside_outlet(s,receivers(s,rows[i-1]["state"] if i else None))
    if outlet is None:
        return False
    _,aim,shirt=outlet
    return (max(margin(s,shirt),projection(s,shirt,4))<=-1.0
            and (aim==held_key(s) or rival_gap>=3.5))

def policy(game,i):
    features=game["features"].copy()
    cfg=features.pop("protect_lead_pass")
    s=game["decisions"][i]["state"]
    if protecting(s) and "pass_review" in features:
        rows=game["decisions"]
        offered = cfg["mode"]=="score" or can_turn_for_support(rows,i)
        if not offered and s["mode"]=="normal":
            for j in range(i-1,max(-1,i-16),-1):
                r=rows[j]
                before=r["state"]
                if before["active"]!=s["active"] or before["score"]!=s["score"] or before["mode"]!="normal":
                    break
                if r.get("proposed_reply")=="p" and r.get("reply")!="p" and can_turn_for_support(rows,j):
                    offered=True
                    break
        if offered:
            features["pass_review"]=dict(features["pass_review"],short_cut=cfg["short_cut"])
    return dict(game,features=features)

def decide(game,i,choose):
    from pass_review import decide as review
    return review(policy(game,i),i,choose)
