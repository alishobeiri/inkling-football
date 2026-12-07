"""Count verified offside restarts in every paired fixture and link them to scorelines."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import argparse
import json
import time
from audit_referee_offsides import inspect
from match_store import save


def review(folder, stage):
    scorefile=folder/(stage+".json")
    refs=folder/stage/"referee-counts.json"
    if not scorefile.is_file() or not refs.is_file():
        return
    report=json.loads(scorefile.read_text())
    counts=json.loads(refs.read_text())
    before=[counts[l]["usual"]["ours"] for l in ("medium","hard")]
    after=[counts[l]["guard"]["ours"] for l in ("medium","hard")]
    match_gate=report.get("match_gate",report["selected"]=="guard")
    offside_gate=all(new<=old for new,old in zip(after,before)) and sum(after)<sum(before)
    report.update(match_gate=match_gate,offside_gate=offside_gate,referee_counts=counts,
                  selected="guard" if match_gate and offside_gate else None)
    save(scorefile,report)


def run(folder, stage):
    design=json.loads((folder/"design.json").read_text())
    target=folder/stage
    modes=list(design["arms"]) if stage=="development" else ["usual",json.loads((folder/"development.json").read_text())["selected"]]
    fixtures={target/level/mode/f"match-{seed}.json":(level,mode) for mode in modes for level,seeds in design["seeds"][stage].items() for seed in seeds}
    audits=target/"referee"
    audits.mkdir(exist_ok=True)
    results={}
    pending={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        while fixtures or pending:
            for path,group in list(fixtures.items()):
                if not path.is_file():continue
                level,mode=group
                dest=audits/f"{level}-{mode}-{path.name}"
                if path.parent.is_symlink():
                    original=path.resolve().parents[2]/"referee"/dest.name
                    if original.exists() and not dest.exists():
                        dest.symlink_to(original)
                if dest.is_file():
                    results[level,mode,path.stem]=json.loads(dest.read_text())
                else:
                    pending[pool.submit(inspect,path)]=(level,mode,path,dest)
                del fixtures[path]
            for job in list(pending):
                if not job.done():continue
                level,mode,path,dest=pending.pop(job)
                record=job.result()
                save(dest,record)
                results[level,mode,path.stem]=record
            if fixtures or pending:time.sleep(2)
    summary={}
    for level in design["seeds"][stage]:
        summary[level]={}
        for mode in modes:
            records=[r for (l,m,_),r in results.items() if l==level and m==mode]
            counts=Counter(e["awarded_to"] for r in records for e in r["offsides"])
            assert len(records)==len(design["seeds"][stage][level])
            summary[level][mode]=dict(matches=len(records),ours=counts[1],theirs=counts[0],unassigned=counts[None],
                  games_without_our_offside=sum(all(e["awarded_to"]!=1 for e in r["offsides"]) for r in records))
    print(summary,flush=True)
    save(target/"referee-counts.json",summary)
    review(folder, stage)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("stage")
    args=parser.parse_args()
    run(args.folder,args.stage)
