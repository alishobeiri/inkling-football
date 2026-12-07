"""Resample whole held-out medium games to keep multiple recoveries from the same game together."""
import json
import numpy as np

from match_store import save
from replay_risky_regains import OUT


if __name__=="__main__":
    blocks=[]
    for p in sorted((OUT/"confirmation").glob("seed-*.json")):
        rows=json.loads(p.read_text())["records"]
        cases=len(rows)
        def counts(m):
            return np.array([sum(isinstance(r["outcomes"][m]["other"],int) for r in rows),
                             sum(r["outcomes"][m]["ga"] for r in rows)])
        blocks.append([cases,*(counts("pass")-counts("usual"))])
    assert len(blocks)==60 and sum(x[0] for x in blocks)==207
    data=np.array(blocks)
    val=data.sum(axis=0)
    rng=np.random.default_rng(232920)
    sample=data[rng.integers(len(data),size=(20000,len(data)))].sum(axis=1)
    ratios=sample[:,1:]/sample[:,:1]*100
    ci=np.percentile(ratios,[2.5,97.5],axis=0)
    res={m:dict(change_per_100=100*val[i+1]/val[0],interval_95=ci[:,i].tolist())
         for i,m in enumerate(("teammate_next","goals_against"))}
    save(OUT/"held-out-paired-uncertainty.json",dict(matches=len(blocks),regains=int(val[0]),paired=res))
    print(res)
