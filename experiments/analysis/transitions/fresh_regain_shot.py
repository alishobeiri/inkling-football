"""Offer the goalward kick reconsideration on the first controlled touch of a defensive recovery."""
from goalward_kick_context import choose_kick
from goalward_trajectory import crosses_between_posts


def reconsider(rows,i,key,choose):
    if key!="s" or i==0:
        return key
    s=rows[i]["state"]
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=0 or not crosses_between_posts(s):
        return key
    if any(r.get("reply")=="s" and r["state"]["active"]==n and r["state"]["score"]==s["score"]
           for r in rows[max(0,i-5):i]):
        return key
    for j in range(i-1,max(-1,i-41),-1):
        z=rows[j]["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==0:
            return key
        if z["possession"][0]==1:
            chosen,votes=choose_kick(s,key,choose,rank_on_split=True,describe_loft=True)
            if votes:
                rows[i]["fresh_regain_shot"]=dict(original=key,votes=votes)
            return chosen
    return key
