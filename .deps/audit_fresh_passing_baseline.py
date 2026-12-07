"""Audit each arriving fixture of the untouched baseline and share its actual whistles with later comparisons."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,time
from compare_early_onside import OUT,setup,audit,SEEDS
from audit_referee_offsides import inspect
from match_store import save

def ref(pair):
    path,target=pair
    if not target.exists():save(target,inspect(path))
def main():
    stage='confirmation';root=setup(stage);folder=root/'medium/usual'
    pending={folder/f'match-{seed}.json' for seed in SEEDS[stage]}
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=set()
        while jobs or pending:
            for p in sorted(pending):
                if len(jobs)>=4:break
                if p.exists():
                    jobs.add(pool.submit(ref,(p,root/'referee'/('medium-usual-'+p.name))));pending.remove(p)
            for j in list(jobs):
                if j.done():j.result();jobs.remove(j)
            if jobs or pending:time.sleep(2)
    audit(stage,'usual')
if __name__=='__main__':main()
