"""Estimate paired effects and retain the score of each seed, separately by study stage."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from actual_pass_results import sample
from compare_leading_offsides import OUT,SEEDS
from match_store import load_match,save
from measure_offside_possession import fixture

def one(args):
    stage,mode,seed=args
    root=OUT/stage
    _,_,p=sample((root,"medium",mode,seed));_,_,_,c=fixture((root,"medium",mode,seed))
    g=load_match(root/"medium"/mode/f"match-{seed}.json")
    a,b=g["score"]
    return mode,seed,[p["all_offsides"],p["reached_teammate"],p["pass_requests"],c["controlled_ours"],c["controlled_theirs"],
                      c["retained_ticks"],c["possessions"],int(a>b),int(a>b and b==0),a,b]

def rates(r,axis):
    n=r.shape[axis];tot=r.sum(axis=axis)
    o,cp,at,home,away,ticks,sp,w,cw,gf,ga=np.moveaxis(tot,-1,0)
    return dict(offsides_per_game=o/n,completion_pct=100*cp/at,controlled_possession_pct=100*home/(home+away),
                mean_spell_s=ticks/(10*sp),wins_per_game=w/n,clean_wins_per_game=cw/n,goals_for_per_game=gf/n,goals_against_per_game=ga/n)

def run(stage):
    modes=("usual","score")
    tasks=[(stage,m,s) for m in modes for s in SEEDS[stage]]
    records={m:{} for m in modes}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for m,s,v in pool.map(one,tasks):records[m][s]=v
    rng=np.random.default_rng(73125)
    draws=rng.integers(0,len(SEEDS[stage]),size=(10000,len(SEEDS[stage])))
    arrays=[np.asarray([records[m][s] for s in SEEDS[stage]]) for m in modes]
    a,b=[rates(v,0) for v in arrays]
    dist1,dist2=[rates(v[draws],1) for v in arrays]
    effects={k:dict(usual=round(float(a[k]),4),score_aware=round(float(b[k]),4),delta=round(float(b[k]-a[k]),4),
        paired_ci95=np.quantile(dist2[k]-dist1[k],[.025,.975]).round(4).tolist()) for k in a}
    save(OUT/stage/"paired-effects.json",dict(method="10,000 paired seed bootstrap samples. Recompute pooled rates from counts in each resample. Estimates are separated by development and fresh confirmation.",effects=effects))
    print(stage,effects,flush=True)
if __name__=="__main__":
    import sys
    run(sys.argv[1])
