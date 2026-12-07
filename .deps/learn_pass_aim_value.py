"""Compare the value of holding aim versus turning in every eligible pass, including successful ones."""
from collections import Counter
import json,sys
from pathlib import Path
from branch_return_run import collect
from replay_aim_changes import replay
from compare_onside_aim import OUT
from compare_dribble_pursuit import CACHE,ROOT
from probe_contested_outlet import BASE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from aim_specificity import conditions

DEST=OUT/"pass-value"
def prepare():
    DEST.mkdir(exist_ok=True)
    definition=dict(train="All eligible passing positions in 40 hard and 20 medium baseline confirmation matches.",
      reserve="All eligible passing positions from 20 hard and 10 medium disjoint baseline development matches.",
      reward="Count a completion only when a different teammate actually controls the ball in open play. Separately count actual native offside whistles, plus completed passes in the final third. Fork both decisions from exactly the same position. Never change a real-match action from a counterfactual result.",
      selection="For one pre-kick observable condition require more completions (at least three), strictly fewer offsides, and at least as many completed passes in the attacking third. Do not lose more than one completion on either difficulty. Require at least twenty positions in ten matches. Maximize net completions, then offsides saved. Repeat unchanged on the reserve before fresh full matches.")
    if (DEST/"design.json").exists():assert definition==json.loads((DEST/"design.json").read_text())
    else:save(DEST/"design.json",definition)
def counts(rows,condition):
    out={}
    for level in ("all","hard","medium"):
        selected=[r for r in rows if (condition=="always" or r["flags"][condition]) and (level=="all" or r["level"]==level)]
        counts={}
        for arm in ("usual","guard"):
            c=Counter(r["outcomes"][arm]["result"] for r in selected)
            counts[arm]=dict(completed=c["teammate"],offside=c["offside"],final_third=sum(r["outcomes"][arm]["result"]=="teammate" and r["outcomes"][arm]["x_m"]>=18.13 for r in selected))
        pairs=Counter((r["outcomes"]["usual"]["result"],r["outcomes"]["guard"]["result"]) for r in selected)
        out[level]=dict(positions=len(selected),matches=len({(r["level"],r["seed"]) for r in selected}),arms=counts,
                      outcome_changes={a:{b:n for (before,b),n in pairs.items() if before==a} for a in sorted({p[0] for p in pairs})},
                      delta={k:v-counts["usual"][k] for k,v in counts["guard"].items()})
    return out
def good(x):
    overall=x["all"];d=overall["delta"]
    return (overall["positions"]>=20 and overall["matches"]>=10 and d["completed"]>=3 and d["offside"]<0 and d["final_third"]>=0
            and min(x[l]["delta"]["completed"] for l in ("hard","medium"))>=-1)
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");prepare()
    cp=(BASE/"confirmation/medium/guard/sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp);all_rows=[]
    try:
        for level in ("medium","hard"):
            arm="guard";folder=BASE/("confirmation" if stage=="train" else "development")/level/arm
            paths=sorted(folder.glob("match-*.json"))
            result=collect(paths,f"all-{stage}-{level}",cache,OUT,__file__)
            byseed={}
            for r in result:byseed.setdefault(r["seed"],[]).append(r)
            for seed,records in byseed.items():
                rows=load_match(folder/f"match-{seed}.json")["decisions"]
                for r in records:
                    i=r["tick"];r["flags"]=conditions(rows,i,rows[i]["reply"]);all_rows.append(r)
        if stage=="train":
            options={k:counts(all_rows,k) for k in all_rows[0]["flags"]}
            candidates=[k for k,v in options.items() if good(v)]
            def rank(k):
                d=options[k]["all"]["delta"];return d["completed"],-d["offside"],d["final_third"]
            chosen=max(candidates,key=rank) if candidates else None
        else:
            chosen=json.loads((DEST/"train.json").read_text())["selected"]
            options={chosen:counts(all_rows,chosen)} if chosen else {}
        broad=counts(all_rows,"always")
        passed=chosen is not None and good(options[chosen])
        save(DEST/(stage+".json"),dict(broad=broad,subsets=options,selected=chosen,passed=passed))
        print(stage,len(all_rows),"broad",broad["all"],"selected",chosen,passed,options[chosen]["all"] if chosen else None,flush=True)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:replay(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
