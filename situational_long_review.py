"""Reassess long deliveries only where the team can afford to redirect play."""
from lead_long_review import policy as review_long
from protect_lead_pass import can_turn_for_support, policy as ordinary, protecting

def available(rows,i,mode):
    if mode=="attack":
        return rows[i]["state"]["ball"][0]>=0
    if mode=="support":
        return can_turn_for_support(rows,i)
    raise ValueError(mode)

def policy(game,i):
    fs=game["features"].copy()
    mode=fs.pop("situational_long_review")
    rows=game["decisions"];s=rows[i]["state"]
    base=dict(game,features=fs)
    if protecting(s) and s["mode"]=="normal":
        if available(rows,i,mode):
            return review_long(base,i)
        # Preserve the pending turn or pass through contact while the same player still has a chance to play it.
        for j in range(i-1,max(-1,i-16),-1):
            r=rows[j];z=r["state"]
            if (z["mode"]!="normal" or z["score"]!=s["score"] or z["active"]!=s["active"]
                    or z["possession"] not in ([0,s["active"]],[-1,-1])):
                break
            if r.get("proposed_reply") in ("l","h") and r.get("reply")!=r["proposed_reply"] and available(rows,j,mode):
                return review_long(base,i)
    fs.pop("lead_long_review")
    return ordinary(base,i)

def decide(game,i,choose):
    from pass_review import decide as review
    return review(policy(game,i),i,choose)
