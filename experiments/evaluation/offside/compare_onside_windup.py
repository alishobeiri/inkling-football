"""Test kick-time screening plus early redirection. Reuse the exact paired incumbent games."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from compare_dribble_pursuit import ROOT, SOURCE, play, eligible
from compare_onside_guard import OUT as PRIOR, SEEDS
from match_store import save
from onside_windup import SYSTEM, briefing

OUT=PRIOR/"queued-pass"
BASE=PRIOR/"development"
REFERENCE=BASE/"hard/guard"


def run(stage):
    OUT.mkdir(exist_ok=True)
    policy=json.loads((REFERENCE/"features.json").read_text())
    policy.pop("offside_guard")
    assert policy==json.loads((SOURCE/"features.json").read_text())
    save(OUT/"design.json",dict(seeds=SEEDS,arms={"usual":"Frozen player","guard":"Screen new passes and redirect queued passes early"},
                                reference=str(BASE), criterion="Require fewer actual offside whistles overall, no increase at either difficulty, and the paired match-performance gate."))
    dest=OUT/stage
    tasks={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for level,seeds in SEEDS[stage].items():
            folder=dest/level
            folder.mkdir(parents=True,exist_ok=True)
            if stage=="development":
                link=folder/"usual"
                if not link.exists():link.symlink_to(BASE/level/"usual",target_is_directory=True)
            else:
                tasks["usual",level]=pool.submit(play,folder/"usual",level,"usual",seeds,"onside_windup",briefing,SYSTEM)
            tasks["guard",level]=pool.submit(play,folder/"guard",level,"early_redirect",seeds,"onside_windup",briefing,SYSTEM,None,REFERENCE)
        results={m:{} for m in ("usual","guard")}
        for (mode,level),job in tasks.items():
            results[mode][level]=job.result()
            print(level,mode,{k:results[mode][level][k] for k in ("wins","clean_wins","goals_for","goals_against")},flush=True)
    if stage=="development":
        for level in SEEDS[stage]:
            results["usual"][level]=json.loads((BASE/level/"usual/summary.json").read_text())
    passed=eligible(results["guard"],results["usual"])
    save(OUT/(stage+".json"),dict(results=results,selected="guard" if passed else None))
    from compare_referee_offsides import review
    review(OUT,stage)
    print("match gate",passed,flush=True)

if __name__=="__main__":run(sys.argv[1])
