"""Check whether the new context was actually available before each remaining own-half giveaway."""
from collections import Counter
from math import dist
import json

from lead_reception import read,headings
from match_store import load_match,save
from play_first_touch_context import OUT,GROUPS,CONFIRM
from review_loft_concessions import origin
from short_pass_projection import UNIT
from shot_preparation import metres


def examine(path):
    g=load_match(path);rs=[*g["decisions"],dict(state=g["final_state"])]
    goal=next((i for i,r in enumerate(rs) if r["state"]["score"][1]),None)
    if goal is None or rs[goal-1]["state"]["score"][0]==0:return
    src=origin(rs,goal)
    if src["kind"]!="own_half_turnover":return
    last=src["tick"];s=rs[last]["state"];n=s["possession"][1];first=last
    while first and rs[first-1]["state"]["possession"]==[0,n] and rs[first-1]["state"]["mode"]=="normal":
        first-=1
    opportunities=[]
    for t in range(max(0,first-6),first):
        row=rs[t];state=row["state"];tag=row.get("lead_contact")
        original=tag["original"] if tag else row["reply"]
        if state["active"]!=n or original not in UNIT:continue
        f=read(state)
        if f is None:continue
        alts=list(dict.fromkeys((original,*headings(f).values())))
        if len(alts)<2:continue
        prior=next((j for j in range(t-1,max(-1,t-18),-1) if rs[j].get("lead_contact")),None)
        opportunities.append(dict(tick=t,shown=bool(tag),changed=bool(tag and tag["original"]!=row["reply"]),
                   usual=original,prior_cue=prior,prior_active=rs[prior]["state"]["active"] if prior is not None else None,
                   opponent=f["rival"],prior_opponent=rs[prior]["lead_contact"]["rival"] if prior is not None else None))
    arrival=rs[first]["state"]
    gap=min(dist(metres(arrival["ours"][n]),metres(q)) for q,on in zip(arrival["theirs"],arrival["theirs_active"]) if on)
    return dict(seed=g["seed"],goal=goal,first=first,last=last,shirt=n,arrival_gap=round(gap,2),
                controlled_at_loss=s["active"]==n,duration_ticks=last-first+1,opportunities=opportunities)


if __name__=="__main__":
    records=[]
    for g,ss in {**GROUPS,**CONFIRM}.items():
        for s in ss:
            r=examine(OUT/g/"coached"/f"match-{s}.json")
            if r:records.append(r)
    totals=Counter()
    for r in records:
        opts=r["opportunities"];offered=any(x["shown"] for x in opts)
        totals.update(cases=1,within_half_second=r["duration_ticks"]<=5,active_at_loss=r["controlled_at_loss"],
                      reading_available=bool(opts),actually_offered=offered,button_changed=any(x["changed"] for x in opts),
                      suppressed_by_recent_cue=not offered and any(x["prior_cue"] is not None for x in opts),
                      suppressed_by_other_player=not offered and any(x["prior_active"] is not None and x["prior_active"]!=r["shirt"] for x in opts))
    save(OUT/"remaining-own-half-losses.json",dict(counts=totals,records=records))
    print(dict(totals),flush=True)
