"""Compare an angled approach and ordinary defending from the same archived positions."""
from collections import Counter
import json
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE, OUT as PROJECT, PARENT, engine, groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save

OUT = PROJECT/"angled-approach"


def main():
    OUT.mkdir(exist_ok=True)
    sets = groups()
    cohorts = dict(development=sets["train"][:40], confirmation=sets["test"])
    save(OUT/"design.json",dict(cohorts={k:[p.name for p in ps] for k,ps in cohorts.items()},method=(
        "In the same carrier-or-runner situations, curve toward a spot 1.65 m into the passing lane from "
        "the projected carrier. Engage personal pressure only when on that side, and end after at most "
        "one second or loss of contact. Restore the same state as the earlier usual, track and direct-press "
        "branches. Compare 15 seconds of identical-policy follow-up. Advance if the runner receives less often, "
        "goals against fall, and at least 90% of our goals and 95% of regains remain. Verify against separate games.")))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage, paths in cohorts.items():
            rows=collect(paths,stage,cache,OUT,__file__)
            existing={(r["seed"],r["tick"]):r for p in paths for r in json.loads(
                (PROJECT/stage/p.name.replace("match-","seed-")).read_text())["records"]}
            assert set(existing)=={(r["seed"],r["tick"]) for r in rows}
            totals={m:Counter() for m in ("usual","press","mark","angle")}
            for r in rows:
                old=existing[r["seed"],r["tick"]]
                assert r["facts"] == old["facts"]
                for m,o in (old["outcomes"]|r["outcomes"]).items():
                    totals[m].update(cases=1,**{k:o[k] for k in ("gf","ga","regained","received")})
                    if m=="angle":
                        totals[m]["pressure_started"]+=o["pressure_started"]
            a,b=totals["angle"],totals["usual"]
            ok=a["ga"]<b["ga"] and a["received"]<b["received"] and a["gf"]>=.9*b["gf"] and a["regained"]>=.95*b["regained"]
            save(OUT/(stage+".json"),dict(totals=totals,passed=ok))
            print(stage,totals,ok,flush=True)
            if not ok:
                break
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],angle_only=True)
    else:
        main()
