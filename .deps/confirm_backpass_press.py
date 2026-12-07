"""Verify the scoring signal after backward passes on a separate, frozen cohort."""
from collections import Counter

from branch_guard_receiver import CACHE,PARENT,ROOT,groups
from branch_high_press import OUT,MODES
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save


if __name__=="__main__":
    files=groups()["test"]
    save(OUT/"backpass-confirmation-design.json",dict(seeds=[p.stem for p in files],
         reason="The general high-regain criterion failed. In 11 backward passes, both tested calls kept the "
                "same seven high regains as normal play, allowed one fewer escape and produced one or two "
                "additional goals. Test that exploratory scoring signal only on backward passes in sixty "
                "independent fixtures. Require strictly higher goals scored or fewer goals against while "
                "preserving the other goal total, high regains and escapes against both controls."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=collect(files,"backpass-confirmation",cache,OUT,str(ROOT/".deps/branch_high_press.py"))
    finally:
        cache.db.close()
    totals={}
    for m in MODES:
        t=Counter()
        for e in cases:
            assert e["trigger"]=="back pass"
            t.update(n=1,**e["outcomes"][m])
        totals[m]=t
    valid=[m for m in ("brief","commit") if all(totals[m]["ga"]<=b["ga"] and totals[m]["gf"]>=b["gf"]
           and (totals[m]["ga"]<b["ga"] or totals[m]["gf"]>b["gf"])
           and totals[m]["escape"]<=b["escape"] and totals[m]["high_regain"]>=b["high_regain"]
           for b in (totals["usual"],totals["screen"]))]
    save(OUT/"backpass-confirmation.json",dict(totals=totals,eligible=valid))
    print(totals,valid,flush=True)
