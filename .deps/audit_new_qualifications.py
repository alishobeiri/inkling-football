"""Verify new medium qualifications end to end and compare the incumbent on the identical fixtures."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
from test_restart_flight import SOURCE,CACHE,ROOT,fixtures
from match_analysis import score_totals
from match_store import save
from qualify_inkling import LADDER

def audit(path, parent=SOURCE, comparison="paired-passing-control"):
    frozen=json.loads((path/"frozen.json").read_text());seeds=frozen["seeds"];assert len(set(seeds))==20 and frozen["difficulty"]=="medium"
    def verify():
        while not (path/"result.json").is_file():time.sleep(2)
        result=json.loads((path/"result.json").read_text())
        def chunk(group):
            proc=subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(path/f"match-{s}.json") for s in group],"--cache",str(CACHE)],cwd=ROOT,stdout=subprocess.PIPE,text=True,check=True)
            return [json.loads(l) for l in proc.stdout.splitlines()]
        with ThreadPoolExecutor(max_workers=3) as pool:rows=[r for g in pool.map(chunk,[seeds[j::3] for j in range(3)]) for r in g]
        records={r["seed"]:r for r in rows}
        assert all(records[s]["verified_decisions"]==3001 and records[s]["score"]==v for s,v in zip(seeds,result["scores"],strict=True))
        (path/"native-replay-audit.txt").write_text("".join(json.dumps(records[s])+"\n" for s in seeds))
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified=pool.submit(verify)
        base=json.loads((parent/"features.json").read_text())
        assert (parent/"sampler-checkpoint.txt").read_text()==(path/"sampler-checkpoint.txt").read_text()
        controls=[g["score"] for g in fixtures(path/comparison,base,seeds)]
        result=verified.result()
    report=dict(seeds=seeds,current=score_totals(result["scores"]),incumbent=score_totals(controls),current_scores=result["scores"],incumbent_scores=controls)
    save(path/comparison/"comparison.json",report)
    print(path.name,report["current"],report["incumbent"],flush=True)

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(audit,[LADDER/"medium"/x for x in sys.argv[1:]]))
    subprocess.run(["/Users/alishobeiri/anaconda3/bin/python","plot_win_rate.py",str(LADDER),str(ROOT/"runs/charts/fresh-medium-progress.png"),"--fresh-tests-only"],cwd=ROOT,check=True)
