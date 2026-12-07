"""Count how often the incumbent actually switches during the attack that leads to a goal."""
from collections import Counter

from isolate_hard_pressure import OUT
from match_store import load_match, save
from probe_pass_handoff import ROOT, SOURCES
from switch_followup import transferred


def main():
    counts=Counter()
    cases=[]
    for source in SOURCES:
        for p in sorted((ROOT/"runs/hard-development"/source/"development/hard/usual").glob("match-*.json")):
            g=load_match(p)
            rs=g["decisions"]+[dict(state=g["final_state"])]
            handoffs=[]
            counts["games"]+=1
            for i,row in enumerate(rs):
                s=row["state"]
                if i and s["score"][1]>rs[i-1]["state"]["score"][1]:
                    age=i-handoffs[-1] if handoffs else None
                    counts["goals_conceded"]+=1
                    counts["successful_switch_in_scoring_attack"]+=age is not None
                    counts["successful_switch_within_10s"]+=age is not None and age<=100
                    cases.append(dict(seed=g["seed"],goal=i,ticks_since_switch=age))
                if s["mode"]!="normal" or s["possession"][0]==0 or (i and s["score"]!=rs[i-1]["state"]["score"]):
                    handoffs.clear()
                if i < len(g["decisions"]) and transferred(rs,i):
                    handoffs.append(i)
                    counts["successful_switches"]+=1
    save(OUT/"earlier-hard-goal-coverage.json",dict(counts=counts,goals=cases))
    print(counts)


if __name__=="__main__":
    main()
