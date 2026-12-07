"""Measure how often any of the legal pass buttons can get to a teammate from the same state."""
from collections import Counter
from fit_delivery_alternatives import load
from measure_delivery_alternatives import OUT
from match_store import save


def main():
    results={};all_rows=sum((load(s) for s in ('screen','confirm')),[])
    for name,f in [('all',lambda v:True),('challenger_under_two_metres',lambda v:v[2]<2),('at_least_two_metres',lambda v:v[2]>=2)]:
        counts=Counter();by={k:Counter() for k in 'plh'}
        for r in all_rows:
            geom=r['routes'];original=r['original'];ar=r['arms']
            if geom: vector=next(iter(geom.values()))['features']
            elif name=='all':vector=[]
            else:continue
            if not f(vector):continue
            options=[k for k in ar if k==original or k in geom and not geom[k]['offside'] and (k!='h' or geom[k]['gain']>=5 and geom[k]['shirt']!=0)]
            completion=lambda v:bool(v['next_touch'] and v['next_touch'][0]==0)
            touch=[k for k in options if completion(ar[k])]; counts.update(positions=1,no_release=not any(ar[k]['kicked'] for k in options),
                  no_completed_delivery=not touch,original_completed=original in touch,alternative_only=bool(touch and original not in touch),
                  all_opponent_first=all(ar[k]['first_other'] is not None and ar[k]['first_other'][0]==1 for k in options))
            for k in ar:
                v=ar[k];by[k].update(attempts=1,released=v['kicked'],completed=completion(v),opponent_before_confirmed_kick=bool(not v['kicked'] and v['first_other'] and v['first_other'][0]==1))
        results[name]=dict(counts=counts,by_button=by)
    save(OUT/'available-delivery-outcomes.json',results); print({k:v['counts'] for k,v in results.items()},flush=True)

if __name__=='__main__':main()
