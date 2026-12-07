"""While ahead, review long or lofted deliveries against the same offside threshold as a short pass."""
from protect_lead_pass import policy as lead_policy, protecting

def policy(game,i):
    fs=game["features"].copy()
    cfg=fs.pop("lead_long_review")
    base=lead_policy(dict(game,features=fs),i)
    if protecting(game["decisions"][i]["state"]):
        fs=base["features"].copy()
        fs["pass_review"]=dict(fs["pass_review"],cut=cfg["long_cut"])
        return dict(base,features=fs)
    return base

def decide(game,i,choose):
    from pass_review import decide as review
    return review(policy(game,i),i,choose)
