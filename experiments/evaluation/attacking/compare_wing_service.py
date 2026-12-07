"""Add a winger-supply arm to the same lineup as the current crossing-only test."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import sys
from compare_dribble_pursuit import play,eligible
from compare_possession_routes import OUT,SEEDS
from match_store import save
from sampling_protocol import MENU_SUFFIX
from wing_service import SYSTEM,CROSS_SYSTEM,briefing

def main(stage):
    name="build_wide"
    design=dict(seeds=SEEDS,cross_system=CROSS_SYSTEM,supply_system=SYSTEM+MENU_SUFFIX,
        method="Add an arm with the same crossing prompt and one extra phase. A short or long ground pass can find an open winger with central support. Check both usual and cross-only on the same frozen seeds. Confirm any candidate on the reserved set; require the same match gate as the other possession variants.")
    if (OUT/"wing-service-design.json").exists():assert json.loads((OUT/"wing-service-design.json").read_text())==design
    else:save(OUT/"wing-service-design.json",design)
    if stage=="design":return
    results={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(play,OUT/stage/level/name,level,name,SEEDS[stage][level],"wing_service",briefing,SYSTEM+MENU_SUFFIX):level for level in ("hard","medium")}
        for f in as_completed(jobs):
            l=jobs[f];results[l]=f.result()
            print(l,{k:results[l][k] for k in ("wins","clean_wins","goals_for","goals_against","choices")},flush=True)
    save(OUT/(stage+"-wing-service.json"),results)

if __name__=="__main__":main(sys.argv[1])
