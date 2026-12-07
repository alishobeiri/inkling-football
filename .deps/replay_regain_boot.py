"""Separate the assisted loft from an untargeted upfield kick after the same recovery."""
from pathlib import Path
import sys

from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save
from replay_risky_regains import CACHE,LATEST,OUT as PROJECT,PARENT,engine,groups,tally

OUT=PROJECT/"shot-clearance"


if __name__=="__main__" and sys.argv[1:2]==["--engine"]:
    engine(Path(sys.argv[2]),sys.argv[3],boot_only=True)
elif __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=groups()
    save(OUT/"design.json",dict(method="Use the native Shoot button in our defensive third as a distance "
         "clearance. Compare an immediate tap and a 0.3-second charge from the exact same recoveries as the "
         "wide loft and named pass. Count actual displacement outside the third, next control and 15-second score."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,paths in (("four-goals",sorted(LATEST.glob("match-*.json"))),
                            ("development",sets["train"][:40]),("confirmation",sets["test"])):
            rows=collect(paths,stage,cache,OUT,__file__)
            summary={m:tally(rows,m) for m in ("boot","drive")}
            save(OUT/(stage+".json"),dict(totals=summary,examples=rows if stage=="four-goals" else []))
            print(stage,summary,flush=True)
    finally:
        cache.db.close()
