"""Summarize the replicated medium results with paired intervals for possession and offside rates."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from actual_pass_results import sample
from compare_situational_long import OUT
from compare_early_onside import OUT as EARLY
from compare_regain_matches import SEEDS
from match_store import load_match,save
from measure_offside_possession import fixture
from measure_lead_pass_effect import rates

def read(args):
    stage,arm,seed=args;root=OUT/stage
    if arm=='usual' and not (root/'referee'/f'medium-usual-match-{seed}.json').exists():root=EARLY/stage
    p=sample((root,'medium',arm,seed))[2];s=fixture((root,'medium',arm,seed))[3]
    g=load_match(root/'medium'/arm/f'match-{seed}.json');a,b=g['score']
    return [p['all_offsides'],p['reached_teammate'],p['pass_requests'],s['controlled_ours'],s['controlled_theirs'],s['retained_ticks'],s['possessions'],a>b,a>b and b==0,a,b]
def main(stage,arm):
    with ProcessPoolExecutor(max_workers=2) as pool:
        sets={m:np.array(list(pool.map(read,[(stage,m,n) for n in SEEDS[stage]]))) for m in ['usual',arm]}
    rng=np.random.default_rng(918531);ids=rng.integers(0,20,(10000,20));a,b=sets.values()
    rt,rv=rates(a,0),rates(b,0);t,v=rates(a[ids],1),rates(b[ids],1)
    stats={k:dict(usual=round(float(rt[k]),4),alternative=round(float(rv[k]),4),delta=round(float(rv[k]-rt[k]),4),paired_95=np.quantile(v[k]-t[k],[.025,.975]).round(4).tolist()) for k in rv}
    save(OUT/stage/(arm+'-paired-effects.json'),dict(method="Matched native medium match seeds, 10,000 paired match-level bootstrap samples, recomputing possession and pass rates from pooled event counts. Results from development and fresh confirmation are reported separately.",effects=stats))
    print(stage,stats['offsides_per_game'],stats['completion_pct'],stats['mean_spell_s'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
