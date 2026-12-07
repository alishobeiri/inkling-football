"""Separate physical turnovers following a kick from immediate challenges on defenders with a lead."""
from collections import Counter
from math import dist
import json

from match_store import load_match,save
from shot_preparation import metres
from test_scoreless_build_out import OUT as BASE,GROUPS as INITIAL
from replicate_scoreless_build_out import OUT as REPEAT,GROUPS as ADDITIONAL

if __name__=="__main__":
    cases=json.loads((REPEAT/"first-concessions.json").read_text())["usual"]["matches"]
    details=[]
    lookup={s:root/g/"usual" for root,cohorts in ((BASE,INITIAL),(REPEAT,ADDITIONAL)) for g,seeds in cohorts.items() for s in seeds}
    for case in cases:
        if case.get("source",{}).get("kind")!="own_half_turnover" or case["score_before"][0]==0:
            continue
        seed=case["seed"];path=lookup[seed]/f"match-{seed}.json"
        game=load_match(path);touches=json.loads((path.parent/"native-touches"/path.name).read_text())["touches"]
        rows=game["decisions"];latest=case["source"]["tick"];start=latest;end=case["goal_frame"]
        z=rows[start]["state"];side,owner=z["possession"]
        assert side==0
        while start and rows[start-1]["state"]["possession"]==[0,owner] and rows[start-1]["state"]["mode"]=="normal":
            start-=1
        their=next((j for j in range(latest+1,end) if rows[j]["state"]["possession"][0]==1),end)
        # A keeper parry (excluded by the possession attribution) or opponent tackle may occur
        # between archived frames. Restrict attribution to their first physical contact.
        intervening=next((t["ms"] for t in touches if t["team"]==1 and latest<=t["tick"]<their+1),None)
        kicks=[t for t in touches if t["team"]==0 and t["shirt"]==owner and start<=t["tick"]<=min(their,latest+8)
                and (intervening is None or t["ms"]<intervening) and t["type"]=="kicked" and
                t["action"] in ("short pass","long pass","high pass","shot","header")]
        entry=rows[start]["state"];me=metres(entry["ours"][owner])
        gap=min(dist(me,metres(q)) for q,on in zip(entry["theirs"],entry["theirs_active"]) if on)
        details.append(dict(seed=seed,before=case["score_before"],goal=case["goal_frame"],first_touch=start,
            turnover=latest,shirt=owner,duration_ticks=latest-start+1,pressed=rows[latest]["action"],
            controlled_at_loss=z["active"]==owner,arrival_gap=round(gap,2),
            physical_release=kicks[-1]["action"] if kicks else None))
    counts=dict(total=len(details),contact_before_loss=sum(d["physical_release"] is not None for d in details),
                no_recorded_release=sum(d["physical_release"] is None for d in details),
                no_release_within_half_second=sum(d["physical_release"] is None and d["duration_ticks"]<=5 for d in details),
                arrival_gap_under_two=sum(d["arrival_gap"]<2 for d in details),controlled_at_loss=sum(d["controlled_at_loss"] for d in details))
    save(REPEAT/"lost-clean-leads-native.json",dict(counts=counts,details=details))
    print(counts)
