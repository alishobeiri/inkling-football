import io,json,sys,time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from verify_evaluation import verify
from match_store import save
ROOT=Path(__file__).resolve().parents[1]
def check(path):
    with redirect_stdout(io.StringIO()) as buffer:
        verify(path,ROOT/"runs/reliability/v03/hosted-actions.sqlite")
    return json.loads(buffer.getvalue().strip().splitlines()[-1])
def run(folder,stage):
    design=json.loads((folder/"design.json").read_text())
    pending={folder/stage/l/"guard"/f"match-{s}.json":l for l,seeds in design["seeds"][stage].items() for s in seeds}
    active={};records={"hard":[],"medium":[]}
    with ProcessPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for p in list(pending):
                if len(active)>=4:break
                if p.exists():active[pool.submit(check,p)]=pending.pop(p)
            for job in list(active):
                if job.done():records[active.pop(job)].append(job.result())
            if pending or active:time.sleep(1)
    assert all(len(records[l])==len(ss) for l,ss in design["seeds"][stage].items())
    save(folder/stage/"verified-reviews.json",records)
    print(sum(len(v) for v in records.values()),sum(r["verified_decisions"] for v in records.values() for r in v),flush=True)
if __name__=="__main__":run(ROOT/"runs/hard-development/offside-attempt-risk"/sys.argv[1],sys.argv[2])
