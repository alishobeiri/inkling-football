"""Score forecast-gated defender handoffs on matched, independently reacting game branches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from learn_switch_recipient import DEST
from match_store import load_match
from play_crowded_warning import read
from replay_switched_defender import OUT as REACT
from study_second_defender import files
from switch_recipient_forecast import probabilities


def records(path,stage,model):
    g=load_match(path)
    out=[]
    for r in read(REACT/stage/path.name.replace('match-','seed-'))['records']:
        s=g['decisions'][r['tick']]['state']
        target=r['tag']['target']
        pp=probabilities(s,model)
        arm=r['arms']['switch']
        assert arm['buttons'][0]=='w' and arm['active_after']==r['arms']['switch_then_read']['active_after']
        out.append((r,pp[target],max(pp,key=pp.get)))
    return out


def main(stage):
    model=read(DEST/'model.json')
    with ProcessPoolExecutor(3) as pool:
        rows=[z for group in pool.map(partial(records,stage=stage,model=model),files()[stage]) for z in group]
    totals=defaultdict(Counter)
    deltas=defaultdict(Counter)
    high=0
    for r,p,likely in rows:
        use=p>=model['target_threshold']
        high+=int(use)
        for policy,choice in [('ordinary','ordinary'),('switch','switch'),('switch_then_read','switch_then_read'),
                              ('forecast_switch','switch' if use else 'ordinary'),
                              ('forecast_switch_then_read','switch_then_read' if use else 'ordinary')]:
            a=r['arms'][choice]
            base=r['arms']['ordinary']
            totals[policy].update(gf=a['gf'],ga=a['ga'],regained=a['regained'],secured=a['secured'],
                                 capped_secure_ticks=a['secure_tick'] or 50,switches=choice!='ordinary')
            deltas[policy][r['seed']]+=int(a['secured'])-int(base['secured'])
    rng=np.random.default_rng(39033)
    intervals={}
    for name,ts in totals.items():
        ts['mean_time_to_secure_capped_s']=round(ts.pop('capped_secure_ticks')/(10*len(rows)),3)
        ds=np.array(list(deltas[name].values()))
        bounds=np.quantile(ds[rng.integers(len(ds),size=(4000,len(ds)))].mean(1),[.025,.975])
        intervals[name]=[round(float(x),3) for x in bounds]
    a,b=totals['ordinary'],totals['forecast_switch_then_read']
    good=(high>=8 and b['secured']>a['secured'] and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'])
    result=dict(positions=len(rows),fixtures=len({r['seed'] for r,_,_ in rows}),above_threshold=high,
                exact_forecast=sum(r['arms']['switch']['active_after']==top for r,_,top in rows),
                totals=dict(totals),interval_for_added_secure_regains_per_fixture=intervals,qualified=good)
    frozen_json(DEST/(stage+'-reactive.json'),result)
    print(stage,result,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
