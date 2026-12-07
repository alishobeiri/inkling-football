"""Independently check the scoring tradeoff from wider marking despite extra box entries."""
from collections import Counter
import json

from branch_guard_receiver import CACHE, PARENT, PLAYERS, ROOT, collect, groups
from evaluate_inkling import DecisionCache
from match_store import save


if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    prior=json.loads((PLAYERS/"development.json").read_text())["totals"]
    assert prior["any"]["ga"]<prior["usual"]["ga"] and prior["any"]["gf"]>prior["usual"]["gf"]
    assert json.loads((PLAYERS/"decision.json").read_text())==dict(stopped="development")
    files=groups()["test"]
    save(PLAYERS/"score-confirmation-design.json",dict(seeds=[p.name for p in files],candidate="any",
        reason="The earlier screen stopped because the wider marking policy allowed three more box entries. "
               "Both goal totals improved. Test scoring independently with the policy frozen. Require fewer "
               "goals conceded and at least as many goals scored as usual and #9-only in these untouched "
               "replay windows. Keep box entries and regains as secondary outcomes."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        rows=collect(files,"players-score-confirmation",cache,PLAYERS,str(ROOT/".deps/branch_guard_receiver.py"))
    finally:
        cache.db.close()
    counts={}
    for mode in ("usual","nine","three","any"):
        c=Counter()
        for row in rows:
            v=row["outcomes"][mode]
            c.update(cases=1,**{k:v[k] for k in ("ga","gf","regained","box","received","changed")})
            if v["target"] is not None:
                c[f"marked_{v['target']}"]+=1
        counts[mode]=c
    success=all(counts["any"]["ga"]<counts[m]["ga"] and counts["any"]["gf"]>=counts[m]["gf"] for m in ("usual","nine"))
    save(PLAYERS/"score-confirmation.json",dict(comparisons=counts,scoring_confirmed=success))
    print(counts,success,flush=True)
