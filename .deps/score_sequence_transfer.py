"""Compare the identical recovery across one reference button and two continuous reference windows."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from inspect_reference_regains import OUT
from match_store import save
from test_regain_distribution import read


if __name__=="__main__":
    report={}
    for stage in ("development","confirmation"):
        read(OUT/"through-reception"/(stage+".json"))
        modes=("usual","button","carrier","receiver")
        metrics=("early_giveaway","exit","kept_three","gf","ga")
        blocks={m:[] for m in modes}
        totals={m:Counter() for m in modes}
        for p in sorted((OUT/"through-reception"/stage).glob("seed-*.json")):
            later=json.loads(p.read_text())["records"]
            first=json.loads((OUT/"two-buttons"/stage/p.name).read_text())["records"]
            assert [(r["seed"],r["tick"]) for r in first]==[(r["seed"],r["tick"]) for r in later]
            score={m:Counter() for m in modes}
            for a,b in zip(first,later):
                assert a["facts"]==b["facts"] and all(a["outcomes"]["usual"][k]==b["outcomes"]["usual"][k] for k in metrics)
                for mode in modes:
                    x=(a if mode in ("usual","button") else b)["outcomes"][mode]
                    score[mode].update(cases=1,**{k:x[k] for k in metrics})
            for m in modes:
                totals[m].update(score[m])
                blocks[m].append([score[m][k] for k in ("cases",*metrics)])
        rng=np.random.default_rng(13811)
        b=np.array(blocks["usual"])
        idx=rng.integers(len(b),size=(15000,len(b)))
        diffs={}
        for m in modes[1:]:
            d=np.array(blocks[m])[:,1:]-b[:,1:]
            samples=d[idx].sum(axis=1)*100/b[idx,0].sum(axis=1)[:,None]
            ci=np.percentile(samples,[2.5,97.5],axis=0)
            diffs[m]={k:dict(per100=100*d[:,j].sum()/b[:,0].sum(),interval=ci[:,j].tolist()) for j,k in enumerate(metrics)}
        report[stage]=dict(totals=totals,paired_differences=diffs)
    save(OUT/"matched-duration-effects.json",report)
    print(report["confirmation"]["totals"])
