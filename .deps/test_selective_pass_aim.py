"""Test whether a small subset preserves the broad replay gains before more full matches."""
from pathlib import Path
import json,sys
from branch_return_run import collect
from learn_pass_aim_value import DEST, OUT, counts, good
from compare_dribble_pursuit import ROOT,CACHE
from probe_contested_outlet import BASE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from aim_specificity import conditions
from replay_aim_changes import replay

def select():
    train=json.loads((DEST/"train.json").read_text());b=train["broad"]["all"];bd=b["delta"]
    def eligible(v):
        a=v["all"];d=a["delta"]
        return (good(v) and a["positions"]<=.65*b["positions"] and d["completed"]>=bd["completed"] and d["offside"]<=bd["offside"])
    rows=[(v["all"]["positions"],k) for k,v in train["subsets"].items() if eligible(v)]
    selected=min(rows)[1] if rows else None
    save(DEST/"selective-design.json",dict(selected=selected,train=train["subsets"].get(selected),method=
         "The best absolute return on training applied to 175 of 177 positions, effectively the broad rule. For a separate more selective attempt choose the smallest condition retaining both net gains (fewer offsides and more completions) on at most 65 percent of the positions. Require the original recovery/attacking-third criteria, then test only this one condition on a separate 30-game paired archive not used in the timing validation. Only promote to a new full match test if this independent validation passes."))
    print(selected,rows)

def test():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    k=json.loads((DEST/"selective-design.json").read_text())["selected"]
    if not k:return
    cache=DecisionCache(CACHE,"",(BASE/"confirmation/medium/guard/sampler-checkpoint.txt").read_text().strip())
    all_rows=[]
    try:
        for level in ("medium","hard"):
            folder=BASE.parent/"shorter-risk-window/development"/level/"usual"
            records=collect(sorted(folder.glob("match-*.json")),f"all-selective-{level}",cache,OUT,__file__)
            paths={}
            for r in records:paths.setdefault(r["seed"],[]).append(r)
            for seed,rs in paths.items():
                game=load_match(folder/f"match-{seed}.json");rows=game["decisions"]
                for r in rs:
                    i=r["tick"];r["flags"]=conditions(rows,i,rows[i]["reply"]);all_rows.append(r)
        v=counts(all_rows,k);passed=good(v)
        save(DEST/"selective-validation.json",dict(selected=k,passed=passed,results=v,broad=counts(all_rows,"always")))
        print(k,passed,v["all"],flush=True)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:replay(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=="select":select()
    else:test()
