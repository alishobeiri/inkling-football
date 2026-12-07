"""Compare full scores, possession outcomes and passing rates on matched completed hard games."""
import json
import sys
from collections import Counter

from match_store import load_match,save
from measure_hard_first_touch import pair,summarize
from test_receipt_outlet_matches import GROUPS,STUDY


def outcome_at_offers(path):
    game=load_match(path)
    rows=game["decisions"]+[dict(state=game["final_state"])]
    usage={"pass":Counter(),"keep":Counter()}
    for i,r in enumerate(rows[:-1]):
        tag=r.get("target_comparison",{})
        if not tag.get("receipt_outlet"):continue
        chosen="pass" if r["reply"]=="p" else "keep"
        c=usage[chosen];c["offered"]+=1
        for z in (q["state"] for q in rows[i+1:i+31]):
            if z["mode"]!="normal" or z["score"]!=r["state"]["score"]:break
            side,shirt=z["possession"]
            if side==1:
                c["opponent_first"]+=1;break
            if side==0 and shirt!=r["state"]["active"]:
                c["teammate_first"]+=1;break
    return usage


def measure(mode,study=STUDY,cohorts=GROUPS,scoreless=False):
    all_cases=[];groups={};used={"pass":Counter(),"keep":Counter()}
    for group,seeds in cohorts.items():
        for m in ("usual",mode):
            d=study/group/m
            rows=json.loads((d/"verified-decisions.json").read_text())
            assert len(rows)==len(seeds) and {r["seed"] for r in rows}==set(seeds)
            assert all(r["verified_decisions"]==3001 for r in rows)
        cases=[pair(group,s,root=study,after_mode=mode,tags=("receipt_outlet",)) for s in seeds]
        groups[group]=summarize(cases)
        all_cases.extend(cases)
        for seed in seeds:
            game=study/group/mode/f"match-{seed}.json"
            if scoreless:
                assert all(row["state"]["score"]==[0,0] for row in load_match(game)["decisions"]
                           if row.get("target_comparison",{}).get("receipt_outlet"))
            for k,c in outcome_at_offers(game).items():used[k].update(c)
    total=summarize(all_cases)
    current,new=total["stats"]["usual"],total["stats"]["touch"]
    check=groups[list(cohorts)[-1]]["stats"]
    passed=(new["goals_against"]<current["goals_against"] and new["clean_wins"]>current["clean_wins"] and
            new["wins"]>=current["wins"] and new["goals_for"]>=.95*current["goals_for"] and
            check["touch"]["goals_against"]<=check["usual"]["goals_against"])
    result=dict(passed=passed,groups=groups,summary=total,used=used,matches=all_cases)
    save(study/(mode+"-results.json"),result)
    print(mode,passed,total["stats"],total["paired"],used,flush=True)


if __name__=="__main__":measure(sys.argv[1])
