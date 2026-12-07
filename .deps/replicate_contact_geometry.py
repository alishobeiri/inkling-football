"""Measure the higher-scoring uncoached comparator on the same independent fixtures."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,sleep
import json
from compare_clean_defenses import frozen_json
from match_store import save
from play_first_touch_context import OUT,CONFIRM,eligible,run,summarize


if __name__=="__main__":
    screen=json.loads((OUT/"screen.json").read_text())
    assert screen["selected"]=="coached" and eligible(screen["overall"]["geometry"],screen["overall"]["usual"])
    frozen_json(OUT/"geometry-repeat-design.json",dict(seeds=CONFIRM,
        method="Geometry alone also met the first 40-game screen, produced the most goals, and differs from the selected "
        "coached player only in its instruction. Measure the frozen runner-up on all the same 40 independent fixtures. "
        "It cannot displace the preselected challenger on this comparison. Report its replication separately; if it "
        "improves clean wins and goals on the new games it can enter a subsequent independent qualification."))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,[(grp,"geometry",ss) for grp,ss in CONFIRM.items()]))
    limit=monotonic()+1800
    while not (OUT/"confirmation.json").exists():
        if monotonic()>limit:raise TimeoutError("Main replication verification is still pending")
        sleep(3)
    r=summarize(CONFIRM,("usual","geometry","coached"))
    r["runner_up_replication_passed"]=eligible(r["overall"]["geometry"],r["overall"]["usual"])
    save(OUT/"geometry-repeat.json",r)
    print(json.dumps(r["overall"]),r["runner_up_replication_passed"],flush=True)
