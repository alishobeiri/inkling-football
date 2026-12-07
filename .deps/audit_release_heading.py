"""Measure aim changes between Inkling's pass request and the referee-confirmed offside kick."""
from collections import Counter
import json
from probe_contested_outlet import BASE
from match_store import load_match,save
from passing_targets import held_key,receivers,receiver_on_heading
from onside_passing import POWER,margin
from moving_offside import projection

def run():
    folder=BASE/"confirmation"
    cases=json.loads((folder/"remaining-offsides.json").read_text())["records"]
    paths={}
    for e in cases:
        if e["category"]=="outfield pass":paths.setdefault((e["level"],e["seed"]),[]).append(e)
    records=[]
    for (level,seed),events in paths.items():
        g=load_match(folder/level/"guard"/f"match-{seed}.json");rows=g["decisions"]
        for e in events:
            t=e["earliest_button"];u=e["release"];k=e["key"];s=rows[t]["state"];n=s["active"];h=held_key(s)
            actual=e["estimated_touch"];who=e["estimated_recipient_at_button"]
            aims=[held_key(rows[j]["state"]) for j in range(t,u+1)]
            moves=[(j-t,rows[j]["reply"]) for j in range(t+1,u+1) if rows[j]["reply"] in "12346789"]
            r=dict(level=level,seed=seed,t=t,release=u,age=u-t,head=h,aims=aims,moves=moves,
                tracked=who,estimated_touch=actual,projected=round(projection(s,who,4),2) if who is not None else None,
                at_button=round(margin(s,who),2) if who is not None else None,
                changed=len(set(aims+[rows[u]["reply"] if rows[u]["reply"] in "12346789" else aims[-1]]))>1,
                actual_was_onside=e["margin_at_button"]<=0)
            records.append(r)
    c=Counter()
    for r in records:
        c["n"]+=1
        c["changed_heading"]+=r["changed"]
        c["known"]+=r["tracked"] is not None
        c["onside_choice"]+=r["at_button"] is not None and r["at_button"]<-.8
        c["changed_from_onside"]+=r["changed"] and r["at_button"] is not None and r["at_button"]<-.8
        c["different_and_onside"]+=r["tracked"]!=r["estimated_touch"] and r["at_button"] is not None and r["at_button"]<-.8
        c["same_shirt_and_onside"]+=r["tracked"]==r["estimated_touch"] and r["at_button"] is not None and r["at_button"]<-.8
    dest=folder/"offside-release-headings.json"
    save(dest,dict(counts=c,ages=Counter(r["age"] for r in records),records=records))
    print(c,Counter(r["age"] for r in records))
if __name__=="__main__":run()
