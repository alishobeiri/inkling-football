"""Measure when calling a second defender helps while Inkling remains on its original shirt."""
from branch_box_approach import CACHE,OUT as BOX,PARENT,ROOT,cohort,compare,groups
from evaluate_inkling import DecisionCache
from match_store import save

OUT = BOX/"support"


def stats(cases,mode,group):
    if group == "midfielder":
        cases = [c for c in cases if c["helper_role"] in (4,5,6,7,8)]
    elif group == "covered":
        cases = [c for c in cases if c["reserve_cover"]]
    return compare(cases,mode,"all")


def favorable(r,minimum):
    return (r.get("positions",0)>=minimum and r["treatment_ga"]<r["usual_ga"] and
            r["treatment_gf"]>=r["usual_gf"] and r["treatment_attack_goal"]<=r["usual_attack_goal"])


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    split = groups()
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in fs] for k,fs in split.items()},
         controls="One native teammate-pressure tap or a call held for up to eight ticks. The controlled player "
                  "remains free to follow their normal defensive route. Only consider calls when the likely "
                  "helper is within ten metres and @ within fifteen. Compare all situations, existing cover "
                  "between the carrier and goal, and predicted midfield helpers. Select a score-improving "
                  "option on at least twenty positions across 100 matches. Confirm fewer goals conceded, equal "
                  "or greater scoring and no more goals in the original attack on twelve or more reserved positions."))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        train = cohort(split["train"],"train",cache,helping=True)
        results = [dict(mode=m,group=g,result=stats(train,m,g)) for m in ("tap_support","track_support")
                   for g in ("all","midfielder","covered")]
        save(OUT/"training.json",results)
        valid = [v for v in results if favorable(v["result"],20)]
        if not valid:
            save(OUT/"decision.json",dict(stopped="training"))
            print("stopped on training",results,flush=True)
            return
        selected = max(valid,key=lambda v:(v["result"]["usual_ga"]-v["result"]["treatment_ga"],
                                            v["result"]["treatment_gf"]-v["result"]["usual_gf"],v["result"]["positions"]))
        save(OUT/"selected.json",selected)
        print("training selected",selected,flush=True)
        test = cohort(split["test"],"test",cache,helping=True)
        r = stats(test,selected["mode"],selected["group"])
        save(OUT/"decision.json",dict(selected=selected["mode"],subset=selected["group"],result=r,advance=favorable(r,12)))
        print("reserved", r,flush=True)
    finally:
        cache.db.close()


if __name__ == "__main__":
    main()
