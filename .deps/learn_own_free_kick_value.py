"""Compare free-kick values against both the usual button and always taking the short outlet."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from home_free_kick import METRICS, UTILITY, estimates, geometry, option
from match_store import load_match, save
from pass_delivery_value import BUTTONS
from play_crowded_warning import read
from probe_own_half_free_kicks import OUT, run
from qualify_coached_delivery import OUT as CHAMPION
from qualify_hard_demonstration_read import OUT as FRESH
from qualify_own_half_outlet_evidence import OUT as PASS


def pack(job):
    name,path=job
    dest=OUT/name/path.name
    if name=='separate_player_games':
        run(job)
    wait(dest)
    game=load_match(path)
    return [(game['decisions'][r['tick']]['state'],r) for r in read(dest)]


def assess(records,cfg):
    totals={k:np.zeros(len(METRICS)) for k in ('usual','always_short','ranked')}
    choices=Counter()
    for s,r in records:
        k=r['usual']
        alt=option(k,estimates(s,r['info'],cfg),cfg['margin']) if k in BUTTONS else k
        choices['changed']+=k!=alt
        for name,button in [('usual',k),('always_short','p'),('ranked',alt)]:
            totals[name]+=[r['arms'][button][m] for m in METRICS]
    deltas=(totals['ranked']-totals['usual'])@UTILITY
    return dict(positions=len(records),changes=choices['changed'],gain=float(deltas/len(records)),
                arms={arm:dict(zip(METRICS,map(int,v),strict=True)) for arm,v in totals.items()})


def main():
    paths={g:sorted(CHAMPION.glob(g+'-*/challenger/match-*.json')) for g in ('screen','confirmation')}
    paths['new_outlet_prompt']=sorted(PASS.glob('screen-*/challenger/match-*.json'))
    paths['separate_player_games']=sorted(FRESH.glob('screen-*/current/match-*.json'))
    assert all(len(ps)==40 for ps in paths.values()) and len({p.name for ps in paths.values() for p in ps})==160
    frozen_json(OUT/'value-design.json',dict(fixtures={k:[p.name for p in v] for k,v in paths.items()},
        metrics=list(METRICS),utility=UTILITY.tolist(),method='Fit eight-second kick outcomes on the first forty only, using field depth, width, '
        'taker approach, held heading, and the two nearest outfield teammates and their space. Select neighborhood and '
        'minimum advantage on the second forty. Report the exact same rule on two further, disjoint forties. '
        'A new option is a ground pass. Preserve access to an existing lob. Benchmark the ordinary player and always pressing short pass.'))
    (OUT/'separate_player_games').mkdir(exist_ok=True)
    result={}
    for g,ps in paths.items():
        with ProcessPoolExecutor(2) as pool:
            events=[r for batch in pool.map(pack,[(g,p) for p in ps]) for r in batch]
        if g=='screen':
            x=np.array([geometry(s,r['info']) for s,r in events])
            y=np.array([[[r['arms'][k][m] for m in METRICS] for k in BUTTONS] for _,r in events],dtype=float)
            cfg=dict(x=x.tolist(),scale=np.maximum(.25,x.std(axis=0)).tolist(),outcomes=y.tolist())
        elif g=='confirmation':
            values=[]
            for n in (12,32,64):
                for cut in (.02,.06,.12):
                    trial=dict(cfg,neighbors=n,margin=cut)
                    values.append(dict(neighbors=n,margin=cut,**assess(events,trial)))
            chosen=max(values,key=lambda v:(v['gain'],v['margin'],v['neighbors']))
            cfg.update(neighbors=chosen['neighbors'],margin=chosen['margin'])
            frozen_json(OUT/'values.json',cfg)
            result['tuning']=chosen
        else:
            result[g]=assess(events,cfg)
        if result:
            save(OUT/'value-results.json',result)
            print(g,result.get(g,result.get('tuning')),flush=True)


if __name__=='__main__':
    main()
