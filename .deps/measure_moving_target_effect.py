"""Quantify the matched effects of following the original runner and preserve the independent cohorts."""
from collections import Counter
from math import comb
import json
import numpy as np
from probe_moving_short_target import OUT
from match_store import save

def row(e,m):
    v=e['outcomes'][m]
    return np.array([v['first'][0]=='offside',v['first'][0]=='completed',v['first'][0]=='completed' and v['first'][2]==e['event']['who'],v['owned_ticks']/10,v['gf'],v['ga']],float)
def stats(rs):
    a=np.stack([row(e,'usual') for e in rs]);b=np.stack([row(e,'track_shirt') for e in rs]);d=b-a;seeds=sorted({e['event']['seed'] for e in rs});rng=np.random.default_rng(249308)
    byseed=[np.flatnonzero([e['event']['seed']==s for e in rs]) for s in seeds];sums=np.array([d[ids].sum(axis=0) for ids in byseed]);sizes=np.array([len(ids) for ids in byseed]);indices=rng.integers(0,len(seeds),(10000,len(seeds)))
    bootstrap=sums[indices].sum(1)/sizes[indices].sum(1)[:,None]
    saved=int(((a[:,0]==1)&(b[:,0]==0)).sum());introduced=int(((a[:,0]==0)&(b[:,0]==1)).sum());n=saved+introduced
    p=min(1,2*sum(comb(n,j) for j in range(min(saved,introduced)+1))/2**n)
    keys=['first_offside','teammate_received','original_shirt_received','our_explicit_control_seconds_until_loss_or_goal','goals_for_within_13s','goals_against_within_13s']
    return dict(positions=len(rs),matches=len(seeds),avoided_calls=saved,introduced_calls=introduced,paired_exact_two_sided_p=p,
                measures={k:dict(usual_total=round(float(a[:,i].sum()),2),tracking_total=round(float(b[:,i].sum()),2),usual_per_position=round(float(a[:,i].mean()),4),tracking_per_position=round(float(b[:,i].mean()),4),paired_95=np.quantile(bootstrap[:,i],[.025,.975]).round(4).tolist()) for i,k in enumerate(keys)})
def main():
    groups={stage:json.loads((OUT/(stage+'.json')).read_text())['events'] for stage in ('archive_a','archive_b')}
    rs=groups['archive_a']+groups['archive_b']
    assert len({(r['event']['seed'],r['event']['tick']) for r in rs})==len(rs)
    measures={k:stats(z) for k,z in [*groups.items(),('both',rs)]}
    save(OUT/'archive-effects.json',dict(method="Each action pair starts from a native-identical snapshot and resumes the same hosted player. Values relate only to geometrically eligible situations. Match-level paired bootstrap intervals resample all positions of a game together. The exact sign test uses discordant offside outcomes; the two sampled stages were fixed before inspecting their results.",cohorts=measures));print(measures['both'],flush=True)
if __name__=='__main__':main()
