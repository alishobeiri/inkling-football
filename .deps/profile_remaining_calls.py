"""Trace the remaining attacking offside calls back to the first kick and its available evidence."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import exp
import json
from compare_leading_offsides import OUT
from match_store import load_match,save
from offside_attempt import facts,initial_request,log_odds
from protect_lead_pass import protecting
from trace_offside_contacts import trace

def one(pair):
    p,ref=pair
    g=load_match(p);rs=g['decisions'];events=[]
    for e in json.loads(ref.read_text())['offsides']:
        if e['awarded_to']!=1:continue
        a=trace(g,e['decision']);a.update(seed=g['seed'],whistle=e['decision'])
        if a['category'] in ('keeper pass','outfield pass'):
            i=a['earliest_button'];s=rs[i]['state'];k=a['key']
            a.update(protecting=protecting(s),score=s['score'],steps_left=s['steps_left'],zone=s['ball'][0],eligible=initial_request(rs,i),
                probability=1/(1+exp(-log_odds(facts(rs,i,k),g['features']['pass_review']['model']))))
        events.append(a)
    return events
if __name__=='__main__':
    for stage in ('development','confirmation'):
        pairs=[(p,OUT/stage/'referee'/('medium-score-'+p.name)) for p in sorted((OUT/stage/'medium/score').glob('match-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for z in pool.map(one,pairs) for r in z]
        save(OUT/stage/'remaining-call-types.json',rs)
        print(stage,Counter(r['category'] for r in rs),Counter((r['key'],r['protecting'],r['eligible']) for r in rs if 'eligible' in r),flush=True)
