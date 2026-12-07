"""Replay every official match, verify hosted choices and identify the start of conceded goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys,time
from pathlib import Path
from audit_offside_qualification import one as inspect_calls
from audit_clean_sheet_losses import inspect as origins
from compare_leading_offsides import OUT,ROOT
from compare_clean_defenses import frozen_json
from match_store import save
from verify_pass_review_matches import check

def audit_one(path):
    verified=check(path);n,whistles=inspect_calls(path)
    events=origins(("medium",path))[3]
    assert len(whistles)==len(events)==verified["score"][1]
    for a,b in zip(events,whistles):
        assert a["tick"]==b["tick"]+1
        a["direct_from_offside"]=b["direct_from_offside"]
    return dict(verification=verified,offsides=n,concessions=events)

def main(folder):
    frozen=json.loads((folder/"frozen.json").read_text())
    assert (folder/"features.json").read_bytes()==(OUT/"confirmation/medium/score/features.json").read_bytes()
    frozen_json(OUT/"official-medium.json",dict(folder=str(folder.relative_to(ROOT))))
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending={folder/f"match-{seed}.json" for seed in frozen["seeds"]};jobs={};rs=[]
        while pending or jobs:
            for p in list(pending):
                if len(jobs)>=4:break
                if p.is_file():
                    jobs[pool.submit(audit_one,p)]=p;pending.remove(p)
            for job in list(jobs):
                if job.done():rs.append(job.result());del jobs[job]
            if pending or jobs:time.sleep(1)
    rs.sort(key=lambda r:r["verification"]["seed"])
    goals=[e for r in rs for e in r["concessions"]]
    totals=dict(matches=len(rs),verified_decisions=sum(r["verification"]["verified_decisions"] for r in rs),
        offsides=sum(r["offsides"] for r in rs),conceded=len(goals),directly_after_offside=sum(e["direct_from_offside"] for e in goals),
        origin=Counter(e["origin"]["kind"] for e in goals))
    assert len(rs)==20 and totals["verified_decisions"]==60020 and totals["conceded"]==json.loads((folder/"result.json").read_text())["goals_against"]
    save(OUT/"official-medium-review.json",dict(folder=str(folder),summary=totals,matches=rs))
    print(totals,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]).resolve())
