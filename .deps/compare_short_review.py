"""Compare a more sensitive check on actual short passes against the confirmed offside-aware player."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor,as_completed
from math import log
from pathlib import Path
import json,sys
from compare_dribble_pursuit import play,eligible
from compare_referee_offsides import review
from compare_completed_review import OUT as CONFIRMED
from label_offside_attempts import OUT as PARENT
from offside_attempt import SYSTEM,log_odds,facts,initial_request
from match_store import load_match,save
from pass_review import briefing
from test_contested_clearance import SOURCE

OUT=PARENT/"shorter-risk-window"
SEEDS={"development":{"hard":list(range(16285,16305)),"medium":list(range(16285,16295))},
       "confirmation":{"hard":list(range(16305,16345)),"medium":list(range(16305,16325))}}
ARMS={"usual":"Confirmed offside-aware policy","guard":"Apply the more sensitive threshold only after Inkling actually selects a short pass."}
def changes(path):
    g=load_match(path);cfg=g["features"]["pass_review"];n=0
    for i,r in enumerate(g["decisions"]):
        if r.get("proposed_reply")=="p" and r["reply"]!="p" and initial_request(g["decisions"],i):
            score=log_odds(facts(g["decisions"],i,"p"),cfg["model"])
            n+=cfg["short_cut"]<=score<cfg["cut"]
    return n
def run(stage):
    OUT.mkdir(exist_ok=True)
    params=json.loads((CONFIRMED/"confirmation/medium/guard/features.json").read_text())["pass_review"].copy()
    params.pop("system");mode=params.pop("mode")
    short_cut=log(.10/.90)
    cfgs={"usual":params,"guard":dict(params,short_cut=short_cut)}
    design=dict(seeds=SEEDS,arms=ARMS,baseline=str(CONFIRMED/"confirmation/medium/guard"),short_probability=.10,
        gate="Use the existing matched-score gate and require native attacking offsides to fall, with no difficulty regressing. Verify actual additional ground passes reconsidered. Examine open-play possession duration and total passing attempts on both stages.")
    if (OUT/"design.json").exists():assert json.loads((OUT/"design.json").read_text())==design
    else:save(OUT/"design.json",design)
    if stage=="design":return
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
    results={a:{} for a in ARMS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(play,OUT/stage/l/a,l,mode,seeds,"pass_review",briefing,SYSTEM,cfgs[a],SOURCE):(l,a) for l,seeds in SEEDS[stage].items() for a in ARMS}
        for job in as_completed(jobs):
            l,a=jobs[job];results[a][l]=job.result()
            print(l,a,[results[a][l][k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
    files=[p for l in SEEDS[stage] for p in (OUT/stage/l/"guard").glob("match-*.json")]
    with ProcessPoolExecutor(max_workers=3) as pool:altered=sum(pool.map(changes,files))
    passed=altered>0 and eligible(results["guard"],results["usual"])
    save(OUT/(stage+".json"),dict(results=results,additional_short_passes_reviewed=altered,selected="guard" if passed else None))
    review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
