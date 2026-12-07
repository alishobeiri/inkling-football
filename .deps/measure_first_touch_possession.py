"""Count actual pass receipts, turnovers and crosses in the full first-touch fixtures."""
from collections import Counter
import sys

from compare_return_first_touch import OUT, SEEDS
from match_store import load_match,save
from measure_possession_routes import results


def main(stage):
    report={}
    keys=("own_half_losses","losses","backward_completed","retained5","observed5","central_cross_receipts","cross_goals")
    for level,seeds in SEEDS[stage].items():
        report[level]={}
        for mode in ("usual","move"):
            total=Counter()
            for seed in seeds:
                g=load_match(OUT/stage/level/mode/f"match-{seed}.json")
                assert g["finished"] and len(g["decisions"])==3001
                metrics,_=results(g)
                total.update(metrics)
            report[level][mode]={k:total[k] for k in keys}
            print(level,mode,report[level][mode],flush=True)
    save(OUT/(stage+"-possession.json"),report)


if __name__=="__main__":main(sys.argv[1])
