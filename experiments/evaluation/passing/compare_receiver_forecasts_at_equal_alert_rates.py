"""Compare warning quality with the two pre-pass models tuned to the same warning volume."""
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from learn_exposed_pass_receiver import OUT as EARLY, evaluate, predictions
from learn_receiver_preparation import OUT as PREP, score
from match_store import save
from play_crowded_warning import read

OUT=PREP/'equal-warning-rates'


def threshold_for_volume(proposals,count):
    maximum={}
    for r,p,_ in proposals:
        identity=r['seed'],r['spell']
        maximum[identity]=max(p,maximum.get(identity,-1))
    order=sorted(maximum.values(),reverse=True)
    assert 0<count<len(order)
    return (order[count-1]+order[count])/2


def main():
    OUT.mkdir(exist_ok=True)
    earlier=read(EARLY/'model.json')
    with np.load(PREP/'preparation.npz',allow_pickle=False) as a:
        net=dict(a)
    budgets=[read(PREP/'results.json')['tune']['alarms'],read(EARLY/'forecast-results.json')['tune']['risk']['alarms']]
    frozen_json(OUT/'design.json',dict(tuning_fixtures=80,warning_budgets=budgets,
        method='Each model chooses a threshold on the same historical tuning fixtures. Match warning counts '
        'by sorting the highest pre-pass score in each carrier possession. At evaluation time warn at the '
        'first qualifying tick, with strictly frozen thresholds. The number of warnings can vary on new games. '
        'Count each actual reception once. Reserve the additional forty as the prospective check.'))
    counts={}
    for group in ('tune','held','current_first','current_repeat','current_prospective','new_matches'):
        while not (PREP/(group+'.npz')).exists():
            sleep(12)
        records=[r for path in sorted((EARLY/group).glob('seed-*.json')) for r in read(path)]
        with np.load(PREP/(group+'.npz'),allow_pickle=False) as data:
            new=score(data,net)
        old=predictions(records,earlier['head'],'risk')
        assert {(r['seed'],r['tick']) for r,_,_ in old}=={(r['seed'],r['tick']) for r,_,_ in new}
        if group=='tune':
            thresholds={str(n):{k:threshold_for_volume(pred,n) for k,pred in [('simple',old),('preparation',new)]}
                        for n in budgets}
            frozen_json(OUT/'thresholds.json',thresholds)
        counts[group]={b:{'simple':evaluate(old,c['simple']),'preparation':evaluate(new,c['preparation'])}
                       for b,c in thresholds.items()}
        if group=='tune':
            assert all(v['simple']['alarms']==v['preparation']['alarms']==int(b) for b,v in counts[group].items())
        save(OUT/'results.json',counts)
        print(group,{b:{k:(z['correct_danger'],z['alarms']) for k,z in v.items()} for b,v in counts[group].items()},flush=True)


if __name__=='__main__':
    main()
