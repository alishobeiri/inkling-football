"""Reproduce the hosted decisions, physics and score for the selected medium passing policy."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,time
from match_store import save
from compare_situational_long import OUT,SEEDS
from verify_pass_review_matches import check

def main(stage,arm):
    root=OUT/stage
    paths=[root/'medium'/arm/f'match-{s}.json' for s in SEEDS[stage]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=set(paths);jobs={};records=[]
        while pending or jobs:
            for p in sorted(pending):
                if len(jobs)>=4:break
                if p.exists():jobs[pool.submit(check,p)]=p;pending.remove(p)
            for j in list(jobs):
                if j.done():records.append(j.result());del jobs[j]
            if pending or jobs:time.sleep(1)
    records.sort(key=lambda r:r['seed']);assert len(records)==20 and sum(r['verified_decisions'] for r in records)==60020
    save(root/(arm+'-verified.json'),records);print(stage,arm,len(records),sum(x['verified_decisions'] for x in records),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
