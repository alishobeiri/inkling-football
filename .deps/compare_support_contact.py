"""Compare the entire support-pass sequence against the incumbent, then reserve fresh confirmation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
from compare_dribble_pursuit import play, eligible
from compare_onside_support import OUT as PRIOR, SEEDS, SOURCE
from compare_referee_offsides import review
from match_store import save
from support_followthrough import SYSTEM,briefing

OUT=PRIOR/"complete-pass"
SUPPORT=PRIOR/"development/hard/guard"

def run(stage):
    OUT.mkdir(exist_ok=True)
    design=dict(seeds=SEEDS,arms={"usual":"Confirmed keeper-backpass player","guard":"Turn to a safe onside outlet, select the short pass, then keep it aimed during wind-up."},
                method="Reuse the matching incumbent development games. Verify offsides and match outcomes before confirmation on previously unused seeds.",
                reference=str(PRIOR/"development"))
    save(OUT/"design.json",design)
    if stage=="design":return
    if stage=="confirmation":
        assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
    results={m:{} for m in ("usual","guard")}
    tasks={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for level,seeds in SEEDS[stage].items():
            folder=OUT/stage/level;folder.mkdir(exist_ok=True,parents=True)
            if stage=="development":
                old=(PRIOR/stage/level/"usual").resolve()
                if not (folder/"usual").exists():(folder/"usual").symlink_to(old,target_is_directory=True)
                results["usual"][level]=json.loads((old/"summary.json").read_text())
            else:
                tasks["usual",level]=pool.submit(play,folder/"usual",level,"usual",seeds,"support_followthrough",briefing,SYSTEM,None,SOURCE)
            tasks["guard",level]=pool.submit(play,folder/"guard",level,"hold",seeds,"support_followthrough",briefing,SYSTEM,None,SUPPORT)
        for (mode,level),t in tasks.items():
            v=results[mode][level]=t.result()
            print(level,mode,[v[k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
    passed=eligible(results["guard"],results["usual"])
    save(OUT/(stage+".json"),dict(results=results,selected="guard" if passed else None))
    review(OUT,stage)

if __name__=="__main__":run(sys.argv[1])
