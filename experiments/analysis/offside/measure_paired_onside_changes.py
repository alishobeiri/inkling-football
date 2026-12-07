"""Compute paired medium-match uncertainty for the offside/possession tradeoff across frozen players."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from actual_pass_results import sample
from compare_early_onside import OUT as EARLY
from compare_long_offsides import OUT as BROAD
from compare_score_early_pass import OUT as LEVEL
from compare_situational_long import OUT as SELECT
from compare_regain_matches import SEEDS
from measure_offside_possession import fixture
from measure_lead_pass_effect import rates
from match_store import load_match,save

def one(args):
    root,m,s=args
    _,_,p=sample((root,'medium',m,s));_,_,_,c=fixture((root,'medium',m,s))
    g=load_match(root/'medium'/m/f'match-{s}.json');a,b=g['score']
    return [p['all_offsides'],p['reached_teammate'],p['pass_requests'],c['controlled_ours'],c['controlled_theirs'],c['retained_ticks'],c['possessions'],a>b,a>b and b==0,a,b]
def main():
    groups=[('usual',EARLY,'usual'),('earlier pass',EARLY,'early'),('early while level or behind',LEVEL,'early'),('stricter long passes',BROAD,'review')]
    if (SELECT/'development.json').exists():groups.extend([('long passes in their half',SELECT,'attack'),('long passes with an outlet',SELECT,'support')])
    seed=SEEDS['development'];values={}
    for name,root,m in groups:
        with ProcessPoolExecutor(max_workers=2) as pool:rs=list(pool.map(one,[(root/'development',m,s) for s in seed]))
        values[name]=np.array(rs)
    rng=np.random.default_rng(2782);boots=rng.integers(0,len(seed),size=(6000,len(seed)))
    base=values['usual'];original=rates(base,0);br=rates(base[boots],1)
    metrics={}
    for name,array in values.items():
        out=rates(array,0);rr=rates(array[boots],1)
        metrics[name]={k:dict(value=round(float(v),4),delta=round(float(v-original[k]),4),paired_ci95=np.quantile(rr[k]-br[k],[.025,.975]).round(4).tolist()) for k,v in out.items()}
    save(EARLY/'development/paired-score-and-possession.json',dict(method="Same 20 medium seeds for every policy. Bootstrap entire fixture pairs 6,000 times and recompute each aggregate rate from the resampled counts. Development data both explored and compared these candidates.",profiles=metrics))
    for n,m in metrics.items():print(n,m['offsides_per_game'],m['mean_spell_s'],flush=True)
if __name__=='__main__':main()
