"""Follow the scoring consequences of changed own-half recoveries in complete paired games."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from audit_own_half_losses import examine
from fit_recovery_sequence import OUT
from match_store import load_match, save


def counts(path):
    game=load_match(path)
    lost,_=examine(game)
    return dict(seed=game["seed"],score=game["score"],own_half_losses=len(lost),
                goals_after_own_half_losses=sum(e["goal"] for e in lost),
                goals_after_regain_and_loss=sum(e["origin"]=="regain" and e["goal"] for e in lost),
                other_goals_against=game["score"][1]-sum(e["goal"] for e in lost))


if __name__=="__main__":
    result={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for stage,size in (("development",20),("confirmation",40)):
            groups={m:sorted((OUT/stage/m).glob("match-*.json")) for m in ("regular","sequence")}
            assert len(groups["regular"])==size and [p.name for p in groups["regular"]]==[p.name for p in groups["sequence"]]
            detail={m:list(pool.map(counts,ps)) for m,ps in groups.items()}
            names=[k for k in detail["regular"][0] if k not in ("seed","score")]
            data={m:np.asarray([[r[k] for k in names] for r in vals]) for m,vals in detail.items()}
            diff=data["sequence"]-data["regular"]
            rng=np.random.default_rng(13875)
            ci=np.percentile(diff[rng.integers(size,size=(10000,size))].mean(axis=1),[2.5,97.5],axis=0)
            totals={m:dict(zip(names,map(int,v.sum(axis=0)))) for m,v in data.items()}
            result[stage]=dict(totals=totals,by_game=detail,difference_per_game={k:dict(
                estimate=float(diff[:,j].mean()),interval95=ci[:,j].tolist()) for j,k in enumerate(names)})
            print(stage,totals,flush=True)
    save(OUT/"possession-and-scoring.json",result)
