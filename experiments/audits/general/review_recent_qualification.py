"""Compare the newly qualified candidate with its former policy on exactly the same 20 medium seeds."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_attack_origins import origins
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from qualify_defensive_trials import CACHE, LADDER
from test_recent_play import RECENT,play,wait_for


def bootstrap(old,new):
    a=np.array(old);b=np.array(new)
    measures={"goals_scored":lambda m:m[:,0],"goals_conceded":lambda m:m[:,1],
              "clean_win":lambda m:((m[:,0]>0)&(m[:,1]==0)).astype(int)}
    rng=np.random.default_rng(61233);idx=rng.integers(0,len(a),(5000,len(a)))
    out={}
    for name,measure in measures.items():
        delta=measure(b)-measure(a)
        out[name]=dict(per_match_change=float(delta.mean()),paired_seed_bootstrap_95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
    return out


def main():
    kind="effective" if "--effective" in sys.argv else "recent"
    name="effects" if kind=="effective" else "defense-full"
    root=RECENT.parent/"effective-play" if kind=="effective" else RECENT
    source=(root/"frozen"/name).resolve()
    frozen=[p for p in (LADDER/"medium").glob("*/frozen.json") if json.loads(p.read_text())["source"]==str(source)]
    if len(frozen)!=1:raise RuntimeError("Expected exactly one registered fresh trial for this candidate.")
    folder=frozen[0].parent;seeds=json.loads(frozen[0].read_text())["seeds"]
    out=root/"qualification-comparison";(out/"usual").mkdir(parents=True,exist_ok=True)
    jobs=[(kind,root,"qualification-comparison",s,"usual") for s in seeds]
    with ProcessPoolExecutor(max_workers=3) as pool:usual=list(pool.map(play,jobs))
    result=wait_for(folder/"result.json")
    assert len(usual)==len(result["scores"])==20
    events=[];unassigned=0;passes=Counter()
    for seed,score in zip(seeds,result["scores"]):
        g=load_match(folder/f"match-{seed}.json");assert g["score"]==score and g["finished"]
        passes.update(passing_stats(g));phases,goals=origins(g);assert goals==score[1]
        for a in phases:
            if a["goals"]:events.append(dict(seed=seed,**a))
        unassigned+=goals-sum(a["goals"] for a in phases)
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",
        *[str(folder/f"match-{s}.json") for s in seeds],"--cache",str(CACHE)],cwd=ROOT,check=True,
        stdout=(folder/"native-replay-audit.txt").open("w"))
    confirmation=json.loads((root/"confirmation.json").read_text())
    save(out/"result.json",dict(seeds=seeds,previous=dict(**score_totals(usual),scores=usual),
        current=dict(**score_totals(result["scores"]),scores=result["scores"],passing=passes),goals=events,
        without_opposing_touch=unassigned,matched_changes=bootstrap(usual,result["scores"]),
        independent_sixty_changes=bootstrap(confirmation["usual"]["scores"],confirmation[name]["scores"])))
    subprocess.run(["/Users/alishobeiri/anaconda3/bin/python","plot_win_rate.py",str(LADDER),
        str(ROOT/"runs/charts/fresh-medium-progress.png"),"--fresh-tests-only"],cwd=ROOT,check=True)
    print("Same fresh seeds",score_totals(usual),score_totals(result["scores"]),flush=True)


if __name__=="__main__":main()
