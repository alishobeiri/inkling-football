"""Sample frequent, exact Inkling prompts from already recorded training situations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_scout import SCOUT_RULES,weights
from evaluate_inkling import DecisionCache,SCENARIO
from player_context import ACTION_KEYS,KEY_TO_ACTION,system_prompt
from team_motion import report as motion_report


if __name__=="__main__":
    folder=ROOT/"runs/tinker-imitation"/sys.argv[1]
    info=json.loads((folder/"features.json").read_text())["demonstration_scout"]
    p=weights(info["path"],info["sha256"])
    records=Counter()
    collections=["observations","corrections"]
    root=folder.parent/("motion" if info.get("geometry")=="team_motion" else "")
    for source in collections:
        for path in sorted((root/source).glob("seed-*.npz")):
            with np.load(path) as data:
                x=data["x"][::3]
            z=np.clip((x-p["mean"])/p["scale"],-8,8)
            for i in range(3):
                z=np.maximum(z@p[f"w{i}"]+p[f"b{i}"],0)
            logits=z@p["w3"]+p["b3"]
            for f,v,top in zip(x,logits,np.argsort(-logits,axis=1)[:,:2]):
                phase=("restart" if not f[4] else "our carrier" if f[2] else "their carrier" if f[1]
                       else "loose ball" if not f[0] else "support")
                k,j=(ACTION_KEYS[i] for i in top)
                if info.get("geometry")=="team_motion":
                    text=motion_report(phase,k,j,f[15],f[17],f[19],f[32],f[28])
                else:
                    degree="clear" if v[top[0]]-v[top[1]]>1 else "slight"
                    text=(f"Phase {phase}. From past demonstrations, the {degree} preference is "
                          f"{k}={KEY_TO_ACTION[k].replace('_',' ')}. Alternative {j}={KEY_TO_ACTION[j].replace('_',' ')}.")
                records[text]+=1
    print("Observed",len(records),"different situations",flush=True)
    systems=[system_prompt(12,SCENARIO,1,(folder/"tactics.txt").read_text().strip()),
             system_prompt(12,SCENARIO,2,(ROOT/"runs/reliability/pressure-controls/central-clearance/tactics.txt").read_text().strip())+"\n"+SCOUT_RULES]
    cache=DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite",systems[0])
    try:
        jobs=[(msg,system) for msg,count in records.most_common(500) if count>=3 for system in systems]
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(lambda job:cache.choose(*job),jobs))
        print("Checked",len(jobs),"exact model requests",flush=True)
    finally:
        cache.db.close()
