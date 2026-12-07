"""Try both actual marking directions from a shared snapshot when two opponents are reachable."""
from collections import Counter

from branch_guard_receiver import CACHE,COMPETING,PARENT,ROOT,collect,groups
from evaluate_inkling import DecisionCache
from match_store import save


if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    COMPETING.mkdir(exist_ok=True)
    splits=groups()
    cohorts={"example":[p for p in splits["train"] if p.stem=="match-11113"],
             "development":splits["train"],"reserved":splits["test"]}
    save(COMPETING/"design.json",dict(sets={k:[p.name for p in v] for k,v in cohorts.items()},
        method="Require two onside reachable runners whose goal-side marking directions differ. Compare both "
               "from the same state and let the identical hosted player resume. Include usual play. "
               "Count whether the first or second runner prevents a goal the other allows, how often either "
               "costs a goal relative to normal play, and full window goals for and against. The filmed example "
               "is illustrative and is never counted a second time in either of the aggregate cohorts."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,files in cohorts.items():
            cases=collect(files,"competing-"+stage,cache,COMPETING,str(ROOT/".deps/branch_guard_receiver.py"))
            results={m:Counter() for m in ("usual","first","second")}
            head=Counter()
            for c in cases:
                o=c["outcomes"]
                for m,t in results.items():
                    t.update(cases=1,**{k:o[m][k] for k in ("ga","gf","regained","box","changed")})
                head.update(first_conceded_fewer=o["first"]["ga"]<o["second"]["ga"],
                            second_conceded_fewer=o["second"]["ga"]<o["first"]["ga"],
                            both_worse_than_usual=min(o["first"]["ga"],o["second"]["ga"])>o["usual"]["ga"])
            save(COMPETING/(stage+".json"),dict(compared=results,head_to_head=head,example=cases if stage=="example" else []))
            print(stage,results,head,flush=True)
    finally:
        cache.db.close()
