"""Calibrate the frozen outlet probabilities using the old tuning matches, then check new fixtures."""
from copy import deepcopy

import numpy as np

from compare_clean_defenses import frozen_json
from first_touch_danger import log_odds
from learn_settled_outlet_risk import OUT, TARGETS, assess, group_rows, vector
from match_store import save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as DEFENSE


def archived(group):
    files=sorted((OUT/group).glob('match-*.json'))
    assert len(files)==40
    return [r for p in files for r in read(p)]


def calibrate(rows,original):
    model=deepcopy(original)
    offsets={}
    for label in TARGETS:
        head=model['heads'][label]
        logits=np.array([log_odds(vector(r,model['geometry']),head) for r in rows])
        target=np.mean([r['labels'][label] for r in rows])
        lo,hi=-10.,10.
        for _ in range(40):
            mid=(lo+hi)/2
            predicted=1/(1+np.exp(-np.clip(logits+mid,-30,30)))
            if predicted.mean()<target:
                lo=mid
            else:
                hi=mid
        offsets[label]=(lo+hi)/2
        head['bias']+=offsets[label]
    return model,offsets


def main():
    dest=OUT/'probability-calibration'
    dest.mkdir(exist_ok=True)
    previous=read(OUT/'design.json')['seeds']
    fresh=sum(read(DEFENSE/'design.json')['screen'],[])
    assert len(set(fresh))==40 and not set(fresh).intersection(sum(previous.values(),[]))
    frozen_json(dest/'design.json',dict(independent_seeds=fresh,method='After observing a settled-turnover '
        'forecast roughly five points high on the previous evaluations, fit an intercept per outcome using '
        'only the older tuning games. This preserves every within-outcome ranking. The earlier screen and '
        'confirmation are retrospective checks. Validate prospectively on the incumbent arm of the forty '
        'new defensive fixtures, regardless of whether the defensive prompt wins.'))
    raw=read(OUT/'model.json')
    calibrated,offsets=calibrate(archived('tune'),raw)
    frozen_json(dest/'model.json',calibrated)
    results={'logit_offsets':offsets}
    for stage in ('screen','confirmation','new_hard_fixtures'):
        rows=(archived(stage) if stage!='new_hard_fixtures'
              else group_rows(DEFENSE,'screen','current',stage))
        results[stage]={n:assess(rows,m)['all']['outcomes'] for n,m in [('raw',raw),('calibrated',calibrated)]}
        save(dest/'results.json',results)
        print(stage,{n:round(v['settled_home_loss']['predicted'],3) for n,v in results[stage].items()},flush=True)


if __name__=='__main__':
    main()
