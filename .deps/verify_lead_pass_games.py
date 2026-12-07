from concurrent.futures import ProcessPoolExecutor
import sys
from compare_leading_offsides import OUT,SEEDS
from match_store import save
from verify_pass_review_matches import check
def run(stage,arm):
    root=OUT/stage
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(check,[root/"medium"/arm/f"match-{s}.json" for s in SEEDS[stage]]))
    assert sum(r["verified_decisions"] for r in records)==len(SEEDS[stage])*3001
    save(root/(arm+"-verified-decisions.json"),records)
    print(stage,arm,len(records),sum(r["frames"] for r in records),flush=True)
if __name__=="__main__":run(*sys.argv[1:])
