"""Identify the likely offending runner from the referee's native restart placement."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from compare_leading_offsides import OUT
from match_store import load_match,save
from tactical_context import xy
from trace_offside_contacts import trace

def runner(rows,i):
    # The native referee sets restartPos to the pitch position of the offending player.
    # Compare the restart spot to the positions just before the reset with a one-tick motion allowance.
    s=rows[i]['state'];z=rows[i+1]['state'];spot=xy(z['ball'])
    fits=[]
    for n,(p,v,on) in enumerate(zip(s['ours'],s['ours_direction'],s['ours_active'])):
        if not on:continue
        a=xy(p);u=xy(v);w=(spot[0]-a[0],spot[1]-a[1]);uv=u[0]*u[0]+u[1]*u[1]
        t=max(0,min(1,(w[0]*u[0]+w[1]*u[1])/uv)) if uv else 0
        fits.append((54.4*dist(spot,(a[0]+t*u[0],a[1]+t*u[1])),n))
    fits.sort()
    if fits[0][0]>1.5 or fits[1][0]-fits[0][0]<1.0:return None
    return fits[0][1],round(fits[0][0],2),round(fits[1][0]-fits[0][0],2)

def one(args):
    p,ref=args;g=load_match(p);rs=g['decisions'];data=[]
    for e in json.loads(ref.read_text())['offsides']:
        if e['awarded_to']!=1:continue
        i=e['decision'];t=trace(g,i);candidate=runner(rs,i);item=dict(seed=g['seed'],whistle=i,category=t['category'],inferred=candidate)
        if candidate and t.get('key') in ('p','l','h'):
            n=candidate[0];j=t['earliest_button'];s=rs[j]['state']
            from onside_passing import margin
            item.update(button=j,kind=t['key'],passer=s['active'],distance_m=round(margin(s,n),2),likely_shirt=t['estimated_recipient_at_button'],nearest_ball=t['estimated_touch'])
        data.append(item)
    return data
def main():
    dst=OUT/'early-onside-ground-pass';summary={}
    for stage in ('development','confirmation'):
        ps=[(p,OUT/stage/'referee'/('medium-score-'+p.name)) for p in sorted((OUT/stage/'medium/score').glob('match-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:items=[r for l in pool.map(one,ps) for r in l]
        clear=[r for r in items if r['inferred'] is not None];chosen=[r for r in clear if r.get('likely_shirt') is not None]
        counts=dict(native_whistles=len(items),located_runner=len(clear),pass_and_heading=len(chosen),another_runner=sum(r['likely_shirt']!=r['inferred'][0] for r in chosen),
                    already_beyond=sum(r['distance_m']>0 for r in chosen),agreement_with_nearest_ball=sum(r['nearest_ball']==r['inferred'][0] for r in chosen))
        summary[stage]=dict(counts=counts,events=items);print(stage,counts,flush=True)
    save(dst/'who-drew-the-whistle.json',dict(method="Native attacking offside calls only. GRF uses the offending player's position as the free-kick location (referee.cpp). Match that spot to the nearest active attacking shirt's swept position over the preceding raw tick, requiring at most 1.5 m of error and a margin of at least 1 m to the next shirt. Pass attribution, when available, is the first native kick in the traced release sequence. Compare to the teammate the held direction suggested at the pass request.",groups=summary))
if __name__=='__main__':main()
