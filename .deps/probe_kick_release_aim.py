"""Compare a single sampled re-aim at actual pass-button release with the original on the same pitch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from branch_return_run import collect
from check_kick_release_aim import OUT,cases,fits
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from fit_receiver_offside_risk import OUT as HIST
from match_store import save
from probe_contested_outlet import OFFICIAL

def source(split):
    rule=json.loads((OUT/"release-validation.json").read_text())["rule"]
    rs=json.loads((OUT/(split+"-release-cases.json")).read_text())
    return [dict(r,rule=rule,support=r["mate"]) for r in rs if fits(r,rule)]
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");cfg=json.loads((OUT/"release-validation.json").read_text());assert cfg["passed"]
    note=dict(rule=cfg["rule"],design="Across every eligible first button release in two independent 60-game cohorts, restore the full engine state, let hosted Inkling reconsider that single real button, then play its usual policy for 10 s or until a goal. Count first onside completions, native offside whistles, subsequent controlled possession, goals scored and conceded. On each set require fewer whistles, more completions or retained ticks, with no scoring regression before testing complete games.")
    save(OUT/"paired-design.json",note)
    path=OUT/(stage+"-release-cases.json")
    if not path.exists():
        assert stage=="test";ps=json.loads((HIST/"sample.json").read_text())["groups"]["test"]
        with ProcessPoolExecutor(max_workers=2) as pool:rows=[v for g in pool.map(cases,ps) for v in g]
        save(path,rows)
    cache=DecisionCache(CACHE,"",(OFFICIAL/"sampler-checkpoint.txt").read_text().strip())
    try:
        rs=[];events=source(stage)
        for l in ("medium","hard"):
            ps=sorted({Path(r["path"]) for r in events if r["level"]==l})
            rs+=collect(ps,"release-"+stage+"-"+l,cache,OUT,__file__)
        totals={}
        for m in ("usual","aim"):
            c=Counter(positions=len(rs),matches=len({(r["event"]["level"],r["event"]["seed"]) for r in rs}))
            for r in rs:
                v=r["outcomes"][m]
                c.update(offsides=v["first"]=="offside",reached=v["first"] in ("onside teammate","our other touch"),named=v["first"]=="onside teammate",
                    controlled_ticks=v["ours"],gf=v["gf"],ga=v["ga"],changed=v["first_key"]!=r["outcomes"]["usual"]["first_key"])
            totals[m]=c
        a,b=totals["aim"],totals["usual"]
        passed=a["offsides"]<b["offsides"] and (a["reached"]>b["reached"] or a["controlled_ticks"]>b["controlled_ticks"]) and a["gf"]>=b["gf"] and a["ga"]<=b["ga"]
        save(OUT/(stage+"-paired.json"),dict(passed=passed,totals=totals));print(stage,passed,totals,flush=True)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        from probe_leave_onside_runner import replay
        replay(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
