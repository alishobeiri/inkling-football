"""Run preset, frozen prompt/context candidates on development seeds, with all results retained."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
experiment=root/'runs/reliability'
p=argparse.ArgumentParser()
p.add_argument("names",nargs="+");p.add_argument("--jobs",type=int,default=2);p.add_argument("--interval",type=int,default=2)
p.add_argument("--seeds",type=int,nargs="+",default=list(range(42,50)))
args=p.parse_args()
def compare(name):
    dest=experiment/name
    cmd=[sys.executable,"-u",str(root/'evaluate_inkling.py'),str(dest),"--view","12","--interval",str(args.interval),
         "--seeds",*map(str,args.seeds),"--cache",str(experiment/'v03/hosted-actions.sqlite')]
    with (dest/'evaluation.log').open('a') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(name,"finished",flush=True)
with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    list(pool.map(compare,args.names))
