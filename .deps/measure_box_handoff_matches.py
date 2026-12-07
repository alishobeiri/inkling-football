"""Audit immediate pressure and time to regain across completed full fixtures."""
from collections import Counter
import json
import sys

from compare_box_receiver_handoffs import OUT, SEEDS, recovery
from finish_ground_outlet_matches import state_hash
from match_store import load_match, save


def events(path):
    g=load_match(path)
    rows=g["decisions"]
    states=[r["state"] for r in rows]+[g["final_state"]]
    records={}
    counts=Counter()
    for j,r in enumerate(rows[:-1]):
        tag=r.get("target_comparison",{})
        if tag.get("box_handoff")!="offer":
            continue
        counts["offered"]+=1
        if r["reply"]!="w":
            continue
        counts["requested"]+=1
        s,switched,after=states[j:j+3]
        if switched["active"]==s["active"]:
            continue
        counts["changed_shirt"]+=1
        counts["reached_helper"]+=switched["active"]==tag["helper"]
        nxt=rows[j+1]
        pressing=nxt["action"]=="pressure"
        if pressing:
            assert nxt.get("target_comparison",{}).get("box_handoff")=="first"
            if after["score"]==switched["score"] and after["mode"]=="normal":
                assert "pressure" in after["sticky"]
            counts["pressure_first"]+=1
        regain=None
        end="window"
        for age,a in enumerate(states[j+2:j+102],1):
            if a["mode"]!="normal" or a["score"]!=switched["score"]:
                end="stoppage"
                break
            if a["possession"][0]==0:
                regain=age
                end="regain"
                break
        else:
            if len(states)-j-2<100:
                end="whistle"
        records[g["seed"],j,state_hash(s),state_hash(switched)]=dict(first=pressing,regain=regain,end=end)
    return counts,records


def summarize(stage):
    arms={}
    event={}
    for m in ("switch","pressure"):
        counts=Counter()
        data={}
        for s in SEEDS[stage]:
            a,d=events(OUT/stage/m/f"match-{s}.json")
            counts.update(a)
            data.update(d)
        event[m]=data
        arms[m]=dict(counts=counts,all_switches=recovery([r["regain"] for r in data.values() if r["end"]!="whistle"]))
    paired=[k for k in event["switch"].keys() & event["pressure"].keys() if event["pressure"][k]["first"] and
            all(event[m][k]["end"]!="whistle" for m in event)]
    for m,d in event.items():
        arms[m]["matched_first_press"]=recovery([d[k]["regain"] for k in paired])
    save(OUT/(stage+"-handoffs.json"),dict(matched=len(paired),matches_with_pairs=len({k[0] for k in paired}),arms=arms))
    print(arms)


if __name__=="__main__":
    summarize(sys.argv[1])
