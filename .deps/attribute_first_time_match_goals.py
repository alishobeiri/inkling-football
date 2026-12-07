"""Trace goals against and inspect the last offered outlet in the same attack."""
from collections import Counter
import json

from match_store import load_match,save
from review_loft_concessions import origin
from test_first_time_regain_outlet import OUT,SEEDS


def main():
    report={}
    for name,folder in (("usual",OUT/"development/usual"),("early",OUT/"development/early"),
                        ("gated",OUT/"danger-gated/development/gated")):
        files=[folder/f"match-{seed}.json" for seed in SEEDS["development"]]
        if not all(p.is_file() for p in files):
            continue
        goals=[]
        for path in files:
            g=load_match(path);rs=g["decisions"]+[dict(state=g["final_state"])]
            for i in range(1,len(rs)):
                if rs[i]["state"]["score"][1]==rs[i-1]["state"]["score"][1]:
                    continue
                event=origin(rs,i)
                start=event["tick"]
                offers=[j for j in range(max(0,start-8),i)
                        if rs[j].get("target_comparison",{}).get("regain_outlet_timing")=="start"]
                goals.append(dict(seed=g["seed"],tick=i,origin=event["kind"],start=start,nearby_offers=offers))
        report[name]=dict(conceded=len(goals),sources=Counter(g["origin"] for g in goals),
                          near_offer=sum(bool(g["nearby_offers"]) for g in goals),events=goals)
    save(OUT/"development-goal-sources.json",report)
    print({m:{k:v for k,v in r.items() if k!="events"} for m,r in report.items()},flush=True)


if __name__=="__main__":
    main()
