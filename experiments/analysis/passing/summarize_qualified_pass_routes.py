"""Combine four disjoint matched medium batches and check the official candidate traces."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np

from compare_pass_and_touch_together import OUT as COMBINED, SEEDS as COMBINED_SEEDS
from compare_pending_pass_matches import verify_one
from compare_two_release_routes import OUT,PREVIOUS,SEEDS
from match_analysis import score_totals
from match_store import save


def read(p):return json.loads(p.read_text())


def run():
    q=read(OUT/"qualification.json")
    official=Path(q["path"])
    seeds=read(official/"frozen.json")["seeds"]
    if sys.argv[1:2]==["verify"]:
        with ProcessPoolExecutor(max_workers=3) as pool:
            checked=list(pool.map(verify_one,[official/f"match-{s}.json" for s in seeds]))
        save(OUT/"official-replayed.json",checked)
        print(len(checked),"official matches replayed",flush=True)
        return
    assert len(read(OUT/"official-replayed.json"))==len(read(OUT/"official-reference/verified.json"))==20
    results={};fixtures=[]
    def batch(label,seeds,base,trial):
        assert len(base)==len(trial)==len(seeds)==20
        def metrics(score):
            a,b=score;return [a>b,a>0 and b==0,a,b]
        pair=np.asarray([metrics(s) for s in trial],dtype=float)-np.asarray([metrics(s) for s in base],dtype=float)
        results[label]=dict(reference=score_totals(base),routes=score_totals(trial),
            gain_clean=int(sum(pair[:,1]>0)),lose_clean=int(sum(pair[:,1]<0)),
            gain_win=int(sum(pair[:,0]>0)),lose_win=int(sum(pair[:,0]<0)))
        fixtures.extend(dict(batch=label,seed=s,reference=u,routes=v) for s,u,v in zip(seeds,base,trial,strict=True))
    matched=(
        ("development",SEEDS["development"],PREVIOUS/"development/usual",OUT/"development/routes"),
        ("confirmation",SEEDS["confirmation"],OUT/"confirmation/usual",OUT/"confirmation/routes"),
        ("combination study",COMBINED_SEEDS["development"],COMBINED/"development/usual",COMBINED/"development/routes"))
    for label,ids,base,trial in matched:
        for folder in (base,trial):assert len(read(folder.parent/(folder.name+"-verified.json")))==20
        batch(label,ids,read(base/"summary.json")["scores"],read(trial/"summary.json")["scores"])
    batch("official medium",seeds,read(OUT/"official-reference/summary.json")["scores"],q["result"]["scores"])
    assert len({f["seed"] for f in fixtures})==80
    for name,rows in (("all",fixtures),("after development",[r for r in fixtures if r["batch"]!="development"])):
        results[name]={arm:score_totals([r[arm] for r in rows]) for arm in ("reference","routes")}
    save(OUT/"paired-medium-results.json",dict(policy=str(PREVIOUS/"players/routes"),official=str(official),qualified=q["result"]["passed"],batches=results,fixtures=fixtures))
    for name,r in results.items():
        print(name, {m:[r[m][k] for k in ("wins","clean_wins","goals_for","goals_against")] for m in ("reference","routes")},flush=True)


if __name__=="__main__":run()
